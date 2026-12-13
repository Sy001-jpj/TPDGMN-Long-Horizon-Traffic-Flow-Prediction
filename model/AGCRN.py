# -*- coding: utf-8 -*-
# AGCRN.py (clean, 4-space indentation, no tabs / control symbols)
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.AGCRNCell import AGCRNCell
from model.AGCN import AVWGCN
from model.TemporalMamba import NodeWiseMambaEncoder
from model.DynGraph import DynamicGraphLearner

class AVWDCRNN(nn.Module):
    """
    Encoder used by the original AGCRN (stacked AGCRNCell).
    """
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim, num_layers=1):
        super(AVWDCRNN, self).__init__()
        assert num_layers >= 1, "At least one DCRNN layer in the Encoder."
        self.node_num = node_num
        self.input_dim = dim_in
        self.num_layers = num_layers

        self.dcrnn_cells = nn.ModuleList()
        self.dcrnn_cells.append(AGCRNCell(node_num, dim_in, dim_out, cheb_k, embed_dim))
        for _ in range(1, num_layers):
            self.dcrnn_cells.append(AGCRNCell(node_num, dim_out, dim_out, cheb_k, embed_dim))
            
    def forward(self, x, init_state, node_embeddings, supports=None):
        """
        x: (B, T, N, D)
        init_state: (num_layers, B, N, hidden_dim)
        """
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim

        seq_length = x.shape[1]
        current_inputs = x
        output_hidden = []

        for i in range(self.num_layers):
            state = init_state[i]  # (B, N, hidden_dim)
            inner_states = []
            for t in range(seq_length):
                state = self.dcrnn_cells[i](
                    current_inputs[:, t, :, :], state, node_embeddings, supports
                )
                inner_states.append(state)
            
            new_h = torch.stack(inner_states, dim=1)  # (B, T, N, hidden_dim)
            
            # Residual Connection
            if current_inputs.shape[-1] == new_h.shape[-1]:
                current_inputs = current_inputs + new_h
            else:
                current_inputs = new_h
                
            output_hidden.append(state)

        return current_inputs, output_hidden  # output_hidden: list[(B,N,H)] length=num_layers

    def init_hidden(self, batch_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.dcrnn_cells[i].init_hidden_state(batch_size))
        return torch.stack(init_states, dim=0)  # (num_layers, B, N, hidden_dim)


class AGCRN(nn.Module):
    """
    Two encoder modes:
      - use_mamba=False: original AGCRN encoder (AVWDCRNN)
      - use_mamba=True : Mamba temporal encoder + adaptive graph conv (AVWGCN) for spatial mixing

    Two prediction modes:
      - autoregressive=False: original 1-shot horizon predictor (end_conv)  -> teacher_forcing_ratio is NOT used
      - autoregressive=True : true autoregressive decoder + scheduled sampling -> teacher_forcing_ratio is used
    """
    def __init__(self, args):
        super(AGCRN, self).__init__()

        # basic
        self.num_node = args.num_nodes
        self.input_dim = args.input_dim
        self.hidden_dim = args.rnn_units
        self.output_dim = args.output_dim
        self.horizon = args.horizon
        self.num_layers = args.num_layers

        self.default_graph = args.default_graph
        self.node_embeddings = nn.Parameter(
            torch.randn(self.num_node, args.embed_dim), requires_grad=True
        )
        # ===== Dynamic graph learner options =====
        self.use_dyn_graph = getattr(args, "use_dyn_graph", False)
        self.dyn_only = getattr(args, "dyn_only", True)
        if self.use_dyn_graph:
            self.dyn_graph = DynamicGraphLearner(
                in_dim=args.input_dim,
                hid_dim=getattr(args, "dyn_hid_dim", 64),
                proj_dim=getattr(args, "dyn_proj_dim", 32),
                topk=getattr(args, "dyn_topk", None),
                dropout=getattr(args, "dyn_dropout", 0.0),
            )
        # ===== Mamba encoder options =====
        self.use_mamba = getattr(args, "use_mamba", False)
        self.mamba_spatial_mix = getattr(args, "mamba_spatial_mix", "last")  # last / all

        if self.use_mamba:
            d_model = getattr(args, "mamba_d_model", self.hidden_dim)
            self.temporal = NodeWiseMambaEncoder(
                input_dim=self.input_dim,
                d_model=d_model,
                hidden_dim=self.hidden_dim,
                n_layers=getattr(args, "mamba_layers", 2),
                d_state=getattr(args, "mamba_d_state", 16),
                d_conv=getattr(args, "mamba_d_conv", 2),
                expand=getattr(args, "mamba_expand", 2),
                dropout=getattr(args, "mamba_dropout", 0.1),
            )
            self.spatial = AVWGCN(self.hidden_dim, self.hidden_dim, args.cheb_k, args.embed_dim)
            self.encoder = None
        else:
            self.temporal = None
            self.spatial = None
            self.encoder = AVWDCRNN(
                node_num=args.num_nodes,
                dim_in=args.input_dim,
                dim_out=args.rnn_units,
                cheb_k=args.cheb_k,
                embed_dim=args.embed_dim,
                num_layers=args.num_layers,
            )

        # ===== Prediction head (non-autoregressive / original) =====
        self.end_conv = nn.Conv2d(
            in_channels=1,
            out_channels=self.horizon * self.output_dim,
            kernel_size=(1, self.hidden_dim),
            bias=True,
        )

        # ===== Autoregressive decoder (true scheduled sampling) =====
        self.autoregressive = getattr(args, "autoregressive", False)
        if self.autoregressive:
            self.decoder_cells = nn.ModuleList()
            # first layer consumes output_dim
            self.decoder_cells.append(
                AGCRNCell(self.num_node, self.output_dim, self.hidden_dim, args.cheb_k, args.embed_dim)
            )
            # upper layers consume hidden_dim
            for _ in range(1, self.num_layers):
                self.decoder_cells.append(
                    AGCRNCell(self.num_node, self.hidden_dim, self.hidden_dim, args.cheb_k, args.embed_dim)
                )
            self.projection = nn.Conv2d(
                in_channels=1,
                out_channels=self.output_dim,
                kernel_size=(1, self.hidden_dim),
                bias=True,
            )

    def _encode(self, source, supports=None):
        """
        Returns:
          enc_last: (B, 1, N, H)
          encoder_hidden_list: list[(B,N,H)] length=num_layers (for autoregressive decoding)
        """
        if self.use_mamba:
            h = self.temporal(source)  # (B, T, N, H)

            if self.mamba_spatial_mix == "all":
                B, T, N, H = h.shape
                h2 = h.reshape(B * T, N, H)
                ####
                spatial_supports = supports
                if supports is not None and supports.dim() == 3:
                    spatial_supports = supports.unsqueeze(1).expand(-1, T, -1, -1).reshape(
                        B * T, N, N
                    )
                h2 = self.spatial(h2, self.node_embeddings, spatial_supports)
                #####
                h2 = h2.view(B, T, N, H)
                last = h2[:, -1, :, :]  # (B, N, H)
            else:
                last = self.spatial(h[:, -1, :, :], self.node_embeddings, supports)  # (B, N, H)

            enc_last = last.unsqueeze(1)  # (B, 1, N, H)
            encoder_hidden_list = [last for _ in range(self.num_layers)]
            return enc_last, encoder_hidden_list

        # original AGCRN encoder
        init_state = self.encoder.init_hidden(source.shape[0])
        enc_out, encoder_hidden_list = self.encoder(source, init_state, self.node_embeddings, supports)
        enc_last = enc_out[:, -1:, :, :]  # (B, 1, N, H)
        return enc_last, encoder_hidden_list
        #####
    def _adaptive_adj(self):
        return F.softmax(
            F.relu(torch.mm(self.node_embeddings, self.node_embeddings.transpose(0, 1))), dim=1
        )

    def get_learned_adj(self):
        if self.use_dyn_graph:
            return self.last_dyn_adj
        return self._adaptive_adj()

    def forward(self, source, targets=None, teacher_forcing_ratio=0.5):
        """
        source : (B, T1, N, input_dim)
        targets: (B, horizon, N, output_dim)  # only used when autoregressive=True
        """
        ########
        supports = None
        if self.use_dyn_graph:
            supports = self.dyn_graph(source)
            self.last_dyn_adj = supports
            if not self.dyn_only:
                adaptive = self._adaptive_adj()
                adaptive = adaptive.unsqueeze(0).expand(source.shape[0], -1, -1)
                supports = 0.5 * (supports + adaptive)
        else:
            self.last_dyn_adj = None
        enc_last, encoder_hidden_list = self._encode(source, supports)
        ########
        # ===== Non-autoregressive (original): one-shot horizon output =====
        if not self.autoregressive:
            out = self.end_conv(enc_last)  # (B, horizon*out_dim, N, 1)
            out = out.squeeze(-1).reshape(-1, self.horizon, self.output_dim, self.num_node)
            out = out.permute(0, 1, 3, 2)  # (B, horizon, N, out_dim)
            return out

        # ===== Autoregressive decoding: true scheduled sampling =====
        decoder_hidden = list(encoder_hidden_list)  # list[(B,N,H)]
        outputs = []

        # initial decoder input: last observed value (clip to output_dim)
        if self.input_dim >= self.output_dim:
            decoder_input = source[:, -1, :, :self.output_dim]  # (B, N, out_dim)
        else:
            decoder_input = torch.zeros(
                source.shape[0], self.num_node, self.output_dim, device=source.device
            )

        for t in range(self.horizon):
            current_input = decoder_input
            next_hidden = []

            for layer_idx, cell in enumerate(self.decoder_cells):
                h = cell(current_input, decoder_hidden[layer_idx], self.node_embeddings, supports)  # (B,N,H)
                next_hidden.append(h)
                current_input = h  # pass to next layer

            decoder_hidden = next_hidden

            step = self.projection(decoder_hidden[-1].unsqueeze(1))  # (B, out_dim, N, 1)
            step = step.squeeze(-1).permute(0, 2, 1)  # (B, N, out_dim)
            outputs.append(step)

            # scheduled sampling
            if self.training and (targets is not None) and (teacher_forcing_ratio > 0):
                use_teacher = torch.rand(1, device=source.device).item() < teacher_forcing_ratio
                if use_teacher:
                    decoder_input = targets[:, t, :, :self.output_dim]
                else:
                    decoder_input = step
            else:
                decoder_input = step

        out = torch.stack(outputs, dim=1)  # (B, horizon, N, out_dim)
        return out

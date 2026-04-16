"""
model.py
--------
LSTM Autoencoder with a Classifier head.

Architecture
────────────
Input  : (batch, seq_len, input_size)
          │
    ┌─────▼──────┐
    │ LSTM Encoder│  → latent  (batch, latent_dim)
    └─────┬───────┘
          ├──────────────────────────────────┐
    ┌─────▼──────┐                   ┌───────▼──────┐
    │LSTM Decoder│                   │  Classifier  │
    └─────┬──────┘                   └───────┬──────┘
          │                                  │
    reconstructed                    class logits
    (batch, seq_len, input_size)     (batch, num_classes)
"""

import torch
import torch.nn as nn
import config


# ─────────────────────────────────────────────────────────────
# 1. LSTM ENCODER
# ─────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    """
    Encodes a pose sequence into a fixed-size latent vector.
    Uses the final hidden state of the last LSTM layer.
    """

    def __init__(self, input_size, hidden_size, num_layers,
                 latent_dim, dropout):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        # Project last hidden state → latent space
        self.fc_latent = nn.Sequential(
            nn.Linear(hidden_size, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),            # bounded latent space
        )

    def forward(self, x):
        """
        x : (batch, seq_len, input_size)
        Returns
            latent : (batch, latent_dim)
            hidden : tuple of LSTM hidden states (for decoder init)
        """
        output, (h_n, c_n) = self.lstm(x)
        # h_n : (num_layers, batch, hidden_size)
        last_hidden = h_n[-1]               # (batch, hidden_size)
        latent      = self.fc_latent(last_hidden)
        return latent, (h_n, c_n)


# ─────────────────────────────────────────────────────────────
# 2. LSTM DECODER
# ─────────────────────────────────────────────────────────────

class LSTMDecoder(nn.Module):
    """
    Reconstructs the original pose sequence from the latent vector.
    Decoder input: latent repeated seq_len times.
    """

    def __init__(self, latent_dim, hidden_size, num_layers,
                 output_size, seq_len, dropout):
        super().__init__()
        self.seq_len = seq_len

        # Project latent → decoder LSTM input size
        self.fc_in = nn.Linear(latent_dim, hidden_size)

        self.lstm = nn.LSTM(
            input_size  = hidden_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_size, output_size)

    def forward(self, latent):
        """
        latent : (batch, latent_dim)
        Returns
            recon : (batch, seq_len, output_size)
        """
        # Expand latent to sequence
        dec_in = self.fc_in(latent)                        # (batch, hidden)
        dec_in = dec_in.unsqueeze(1).repeat(1, self.seq_len, 1)  # (batch, T, hidden)

        output, _ = self.lstm(dec_in)                      # (batch, T, hidden)
        recon     = self.fc_out(output)                    # (batch, T, output_size)
        return recon


# ─────────────────────────────────────────────────────────────
# 3. CLASSIFIER HEAD
# ─────────────────────────────────────────────────────────────

class PoseClassifier(nn.Module):
    """
    Multi-layer classifier that maps latent → exercise class logits.
    Dropout for regularization.
    """

    def __init__(self, latent_dim, num_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, latent):
        return self.net(latent)   # (batch, num_classes)


# ─────────────────────────────────────────────────────────────
# 4. FULL MODEL
# ─────────────────────────────────────────────────────────────

class LSTMAutoencoderClassifier(nn.Module):
    """
    Combined LSTM Autoencoder + Classifier.

    Forward pass returns a dict with keys:
        'latent'       : (batch, latent_dim)
        'reconstructed': (batch, seq_len, input_size)
        'logits'       : (batch, num_classes)
    """

    def __init__(self, input_size, hidden_size, num_layers,
                 latent_dim, seq_len, num_classes, dropout):
        super().__init__()

        self.encoder    = LSTMEncoder(input_size, hidden_size,
                                      num_layers, latent_dim, dropout)
        self.decoder    = LSTMDecoder(latent_dim, hidden_size,
                                      num_layers, input_size,
                                      seq_len, dropout)
        self.classifier = PoseClassifier(latent_dim, num_classes, dropout)

    def forward(self, x):
        latent, _     = self.encoder(x)
        reconstructed = self.decoder(latent)
        logits        = self.classifier(latent)

        return {
            "latent"        : latent,
            "reconstructed" : reconstructed,
            "logits"        : logits,
        }

    def encode(self, x):
        """Inference-time: return only the latent vector."""
        latent, _ = self.encoder(x)
        return latent

    def classify(self, x):
        """Inference-time: return predicted class index."""
        latent, _ = self.encoder(x)
        logits    = self.classifier(latent)
        return logits.argmax(dim=-1)


# ─────────────────────────────────────────────────────────────
# 5. FACTORY  (creates model from config)
# ─────────────────────────────────────────────────────────────

def build_model(num_classes: int) -> LSTMAutoencoderClassifier:
    model = LSTMAutoencoderClassifier(
        input_size  = config.INPUT_SIZE,
        hidden_size = config.HIDDEN_SIZE,
        num_layers  = config.NUM_LAYERS,
        latent_dim  = config.LATENT_DIM,
        seq_len     = config.SEQ_LEN,
        num_classes = num_classes,
        dropout     = config.DROPOUT,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model built — trainable parameters: {n_params:,}")
    return model


# ─────────────────────────────────────────────────────────────
# 6. COMBINED LOSS
# ─────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Loss = α × reconstruction_MSE  +  β × classification_CrossEntropy
    """

    def __init__(self, alpha=0.7, beta=0.3):
        super().__init__()
        self.alpha  = alpha
        self.beta   = beta
        self.mse    = nn.MSELoss()
        self.ce     = nn.CrossEntropyLoss()

    def forward(self, outputs: dict, targets_seq, targets_cls):
        """
        outputs     : dict from model.forward()
        targets_seq : original input sequence  (batch, T, features)
        targets_cls : class indices            (batch,)
        """
        recon_loss = self.mse(outputs["reconstructed"], targets_seq)
        cls_loss   = self.ce(outputs["logits"], targets_cls)
        total      = self.alpha * recon_loss + self.beta * cls_loss
        return total, recon_loss.item(), cls_loss.item()

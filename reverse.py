"""Bidirectional template retrieval from complete prescriptions."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from views import DEVICE, graphs, normalize


class TemplateModel(nn.Module):
    def __init__(self, symptoms, herbs, graph, gates, herb_vectors):
        super().__init__()
        self.register_buffer("graph", graph)
        self.register_buffer("gates", gates)
        self.register_buffer("herb_vectors", herb_vectors)
        self.interaction = nn.Linear(symptoms, 108)
        self.symptom_layers = nn.Sequential(
            nn.LayerNorm(108), nn.Linear(108, 108), nn.GELU(), nn.Dropout(0.15)
        )
        self.item_id = nn.Linear(herbs, 108, bias=False)
        self.item_name = nn.Linear(herb_vectors.shape[1], 108, bias=False)
        self.formula_layers = nn.Sequential(nn.LayerNorm(108), nn.Linear(108, 108), nn.GELU())
        self.symptom_head = nn.Linear(108, herbs)
        self.formula_head = nn.Linear(108, herbs)

    def encode_symptoms(self, x):
        coupled = (x * self.gates) @ self.graph
        hidden = F.gelu(self.interaction(x + 0.40 * coupled))
        return hidden + self.symptom_layers(hidden)

    def encode_prescriptions(self, y):
        averaged = y / y.sum(dim=1, keepdim=True).clamp_min(1)
        hidden = self.item_id(y) + 0.55 * self.item_name(averaged @ self.herb_vectors)
        return hidden + self.formula_layers(hidden)


def train_model(tx, ty, sx, hx):
    torch.manual_seed(8221)
    _, related, gates = graphs(tx, ty, sx)
    model = TemplateModel(tx.shape[1], ty.shape[1], related, gates, hx).to(DEVICE)
    size = ty.sum(dim=1, keepdim=True)
    gains = 2 * ty / (5 + size)
    with torch.no_grad():
        bias = gains.mean(dim=0).clamp(1e-5, 1 - 1e-5).logit()
        model.symptom_head.bias.copy_(bias)
        model.formula_head.bias.copy_(bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 18, eta_min=0.0003)
    for _ in range(18):
        for rows in torch.randperm(len(tx), device=DEVICE).split(512):
            cases, prescriptions = model.encode_symptoms(tx[rows]), model.encode_prescriptions(
                ty[rows]
            )
            association = ty[rows] @ ty[rows].T
            expected = association / (size[rows] + size[rows].T - association).clamp_min(1)
            expected = normalize(expected.square())
            matching = (F.normalize(cases, dim=1) @ F.normalize(prescriptions, dim=1).T) / 0.16
            alignment = -(expected * matching.log_softmax(dim=1)).sum(dim=1).mean()
            direct = F.binary_cross_entropy_with_logits(model.symptom_head(cases), gains[rows])
            reconstruction = F.binary_cross_entropy_with_logits(
                model.formula_head(prescriptions), gains[rows]
            )
            loss = direct + 0.023 * alignment + 0.24 * reconstruction
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model.eval()


def reverse_model(embedding, symptom, mass):
    torch.manual_seed(5139)
    width = embedding.shape[1]
    prior = ((symptom * mass[:, None]).sum(dim=0) + 0.5) / (mass.sum() + 1)
    head = nn.Sequential(
        nn.LayerNorm(width),
        nn.Linear(width, width),
        nn.GELU(),
        nn.Dropout(0.12),
        nn.Linear(width, symptom.shape[1]),
    ).to(embedding.device)
    with torch.no_grad():
        head[-1].bias.copy_(prior.clamp(1e-6, 1 - 1e-6).logit())
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0028, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 15, eta_min=0.0003)
    weight = (mass + 0.5).pow(0.60)
    weight /= weight.mean()
    for _ in range(15):
        for rows in torch.randperm(len(mass), device=mass.device).split(640):
            values = head(embedding[rows])
            likelihood = F.binary_cross_entropy_with_logits(
                values, symptom[rows], reduction="none"
            ).mean(dim=1)
            loss = (likelihood * weight[rows]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return head.eval(), prior


def retrieve(tx, ty, x, sx, hx):
    model = train_model(tx, ty, sx, hx)
    items, recipe, frequency = torch.unique(ty, dim=0, return_inverse=True, return_counts=True)
    with torch.no_grad():
        embedding = torch.cat([model.encode_prescriptions(part) for part in items.split(512)])
    mass = frequency.float()
    appearances = tx.new_zeros((len(items), tx.shape[1])).index_add_(0, recipe, tx)
    actual = appearances / mass[:, None]
    inverse, prior = reverse_model(embedding, actual, mass)
    recipe_value = 2 * items / (5 + items.sum(dim=1, keepdim=True))
    representation = F.normalize(embedding, dim=1)
    estimates = []
    with torch.inference_mode():
        back = torch.cat([inverse(part).sigmoid() for part in embedding.split(512)])
        calibrated = (appearances + 9 * back) / (mass[:, None] + 9)
        contrast = ((calibrated + 0.00025) / (prior + 0.00025)).log().clamp(-3.6, 3.6)
        rarity = (1 + (len(tx) / (7 + tx.sum(dim=0))).log1p()).sqrt()
        default = normalize(recipe_value.mean(dim=0, keepdim=True))
        for rows in np.array_split(np.arange(len(x)), 18):
            query = x[rows]
            hidden = model.encode_symptoms(query)
            similarity = F.normalize(hidden, dim=1) @ representation.T
            bidirectional = normalize(query * rarity) @ contrast.T
            raw = similarity / 0.115 + 0.23 * (mass + 0.5).log()
            # Calibrated reverse evidence separates formulas with similar latent scores.
            fresh = raw + 0.43 * bidirectional
            probability, selected = fresh.topk(100, dim=1)
            weights = probability.softmax(dim=1)
            evidence = recipe_value[selected]
            retrieved = (evidence * weights[:, :, None]).sum(dim=1)
            derived = normalize(retrieved + 0.013 * default)
            direct = normalize(model.symptom_head(hidden).sigmoid())

            estimates.append((0.53 * derived + 0.47 * direct).cpu())
    return torch.cat(estimates).numpy()

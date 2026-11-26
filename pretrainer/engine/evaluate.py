"""Post-training evaluation: linear probes, kNN transfer and representation cosines."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pretrainer.models.losses import gram_loss


@torch.no_grad()
def collect_all(module, loader, max_images=None):
    """Return ``(student_cls, teacher_cls, labels)`` on CPU, one row per image."""
    s_cls, t_cls, ys = [], [], []
    seen = 0
    for x, y in loader:
        x = x.to(module.device)
        (cls_s, _), (cls_t, _) = module(x)
        s_cls.append(cls_s.float().cpu())
        t_cls.append(cls_t.float().cpu())
        ys.append(y.cpu())
        seen += x.size(0)
        if max_images is not None and seen >= max_images:
            break
    cut = slice(None, max_images)
    return (
        torch.cat(s_cls)[cut],
        torch.cat(t_cls)[cut],
        torch.cat(ys)[cut],
    )


@torch.no_grad()
def patch_gram_cosine(module, loader, batches=20):
    """Return sample-weighted CLS-distance and patch-Gram cosines.

    The CLS term compares within-batch pairwise-distance structure (RKD-D
    potential), since teacher and student CLS dimensions differ. Weighting by
    batch size keeps a smaller final batch from counting as a full batch.
    """
    cls_total = gram_total = count = 0
    for index, (x, _) in enumerate(loader):
        if index >= batches:
            break
        x = x.to(module.device)
        (cls_s, patch_s), (cls_t, patch_t) = module(x)
        s = cls_s.float()
        t = cls_t.float().to(s.device)
        dist_s = torch.cdist(s, s)
        dist_t = torch.cdist(t, t)
        batch = x.size(0)
        cls_total += (
            F.cosine_similarity(dist_s.flatten(1), dist_t.flatten(1), dim=1).mean().item()
            * batch
        )
        gram_total += (1.0 - gram_loss(patch_s, patch_t)).item() * batch
        count += batch
    return cls_total / count, gram_total / count


def knn_transfer(bank_features, bank_labels, query_features, query_labels, k=20, chunk=1024):
    """kNN accuracy of ``query`` against a disjoint labeled reference bank."""
    z_bank = F.normalize(bank_features.float(), dim=-1)
    z_query = F.normalize(query_features.float(), dim=-1)
    bank_labels = bank_labels.to(z_bank.device)
    query_labels = query_labels.to(z_query.device)
    k = min(k, len(z_bank))

    correct = 0
    for start in range(0, len(z_query), chunk):
        stop = min(start + chunk, len(z_query))
        similarity = z_query[start:stop] @ z_bank.T
        votes = bank_labels[similarity.topk(k, dim=1).indices]
        correct += (torch.mode(votes, dim=1).values == query_labels[start:stop]).sum().item()
    return correct / len(z_query)


def linear_probe_accuracy(
    train_features,
    train_labels,
    test_features,
    test_labels,
    num_classes=None,
    steps=200,
    lr=0.1,
    weight_decay=1e-4,
):
    """Top-1 accuracy of an LBFGS logistic-regression probe on L2-normalized features."""
    device = train_features.device
    z_train = F.normalize(train_features.float(), dim=-1)
    z_test = F.normalize(test_features.float(), dim=-1)
    train_labels = train_labels.long().to(device)
    test_labels = test_labels.long().to(device)
    if num_classes is None:
        num_classes = int(max(train_labels.max(), test_labels.max()).item()) + 1

    classifier = torch.nn.Linear(z_train.shape[1], num_classes).to(device)
    optimizer = torch.optim.LBFGS(
        classifier.parameters(), lr=lr, max_iter=steps, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(classifier(z_train), train_labels)
        loss = loss + weight_decay * sum(p.pow(2).sum() for p in classifier.parameters())
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        predictions = classifier(z_test).argmax(-1)
    return (predictions == test_labels).float().mean().item()


@torch.no_grad()
def evaluate_module(
    module,
    datamodule,
    split="test",
    max_images=None,
    patch_batches=20,
    k=20,
    probe_steps=200,
):
    """Evaluate a distilled module with the transfer protocol."""
    loader = {"test": datamodule.test_dataloader, "val": datamodule.val_dataloader}[split]()
    was_training = module.training
    module.eval()
    try:
        student, teacher, labels = collect_all(module, loader, max_images=max_images)
        cls_cos, gram_cos = patch_gram_cosine(module, loader, batches=patch_batches)
        metrics = {
            "num_images": int(len(labels)),
            "cls_cos": cls_cos,
            "patch_gram_cos": gram_cos,
        }

        bank_s, bank_t, bank_labels = collect_all(module, datamodule.bank_dataloader())
        num_classes = getattr(datamodule, "num_classes", None)
        for name, bank, query in (
            ("student", bank_s, student),
            ("teacher_raw", bank_t, teacher),
        ):
            metrics[f"probe_full_{name}"] = linear_probe_accuracy(
                bank, bank_labels, query, labels, num_classes=num_classes, steps=probe_steps
            )
            metrics[f"knn_full_{name}"] = knn_transfer(
                bank, bank_labels, query, labels, k=k
            )
        return metrics
    finally:
        module.train(was_training)


@torch.no_grad()
def evaluate_supervised(module, loader, max_images=None):
    """Loss and top-1 accuracy of a supervised module on ``loader``."""
    was_training = module.training
    module.eval()
    device = getattr(module, "device", None)
    loss_total = correct = total = 0
    try:
        for x, y in loader:
            if max_images is not None:
                remaining = max_images - total
                if remaining <= 0:
                    break
                if x.size(0) > remaining:
                    x, y = x[:remaining], y[:remaining]
            if device is not None:
                x = x.to(device)
            logits = module(x)
            y = y.to(logits.device)
            loss = F.cross_entropy(logits.float(), y)
            batch = y.numel()
            loss_total += loss.item() * batch
            correct += (logits.argmax(-1) == y).sum().item()
            total += batch
            if max_images is not None and total >= max_images:
                break
        return {
            "num_images": int(total),
            "test_loss": loss_total / total,
            "test_acc": correct / total,
        }
    finally:
        module.train(was_training)

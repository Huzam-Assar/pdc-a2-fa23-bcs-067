"""Food-101 trainer for PDC Assignment-2 (FA23-BCS-067, Muhammad Huzam Assar).

Runs as a Kaggle script kernel on GPU T4 x2 (pushed with `kaggle kernels push -p kaggle/`).

Two cases:
  * First run  (checkpoint dataset has no model.pt): ImageNet-pretrained ResNet-50,
    trained on all of train.txt for EPOCHS epochs. Epoch 1 runs on ONE GPU and the
    remaining epochs on TWO GPUs (DataParallel), so the 1-GPU vs 2-GPU epoch time
    comes out of the same run.
  * Later runs (checkpoint dataset has model.pt): load it and train 5 more epochs on
    the new batch rows + 30,000 random train.txt images.

Writes /kaggle/working/model.pt and /kaggle/working/metrics.json.
Accuracy = top-1 on test.txt (never trained on).
"""
import csv, io, json, os, random, shutil, sys, time, zipfile
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms as T

# ---------------------------------------------------------------- settings
STUDENT_ID = "FA23-BCS-067"
SEED = 366760647                 # from config/FA23-BCS-067.json
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
BATCH_SLUG = "fa23-bcs-067-batches"
CKPT_SLUG = "fa23-bcs-067-checkpoint"
FIRST_EPOCHS = 16
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000
BATCH_PER_GPU = 64
WORKERS = os.cpu_count() or 4
OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.2f} min]", *a, flush=True)


# ---------------------------------------------------------------- locate inputs
class FoodSource:
    """Food-101 either as extracted folders (meta/, images/) or as the zip that
    dansbecker/food-101 ships (food-101.zip containing a 5 GB food-101.zip made on macOS,
    whose zip64 offsets are broken past 4 GB -> we repair the offsets and read in place)."""
    def __init__(self):
        self.root, self.zpath, self.infos = None, None, None
        # Prefer the zip: one 5 GB sequential copy to local disk (~30 s) is far faster than
        # cold random reads of 101k small files from the /kaggle/input network mount (~90 img/s).
        zips = [Path(d) / f for d, ds, fs in os.walk(INPUT) for f in fs if f.endswith(".zip") and "food" in f.lower()]
        if not zips:
            for dirpath, dirnames, filenames in os.walk(INPUT):
                dirnames[:] = [d for d in dirnames if d != "images"]
                p = Path(dirpath)
                if (p / "meta" / "classes.txt").exists() and (p / "images").is_dir():
                    self.root = p
                    return
            raise SystemExit("Food-101 not found under /kaggle/input")
        outer = zipfile.ZipFile(zips[0])
        inner = [i for i in outer.infolist() if i.filename.endswith(".zip")]
        if inner:                                  # zip inside zip -> copy inner to local disk once
            self.zpath = "/tmp/food-101.zip"
            if not os.path.exists(self.zpath):
                with outer.open(inner[0]) as src, open(self.zpath, "wb") as dst:
                    shutil.copyfileobj(src, dst, 64 << 20)
        else:
            self.zpath = str(zips[0])
        zf = zipfile.ZipFile(self.zpath)
        fix_zip_offsets(zf)
        self.infos = {}
        for zi in zf.infolist():
            n = zi.filename
            if n.startswith("__MACOSX") or "/._" in n:
                continue
            if "/images/" in n and n.endswith(".jpg"):
                self.infos[n.split("/images/")[1][:-4]] = zi
            elif "/meta/" in n:
                self.infos["meta/" + n.split("/meta/")[1]] = zi
        self._zf, self._pid = zf, os.getpid()

    def _z(self):
        if self._zf is None or self._pid != os.getpid():   # one handle per DataLoader worker
            self._zf, self._pid = zipfile.ZipFile(self.zpath), os.getpid()
        return self._zf

    def __getstate__(self):
        d = dict(self.__dict__); d["_zf"] = None; return d

    def meta(self, name):
        if self.root:
            return (self.root / "meta" / name).read_text()
        return self._z().open(self.infos["meta/" + name]).read().decode()

    def has(self, img_id):
        return (self.root / "images" / f"{img_id}.jpg").exists() if self.root else img_id in self.infos

    def open_image(self, img_id):
        if self.root:
            return Image.open(self.root / "images" / f"{img_id}.jpg")
        return Image.open(io.BytesIO(self._z().open(self.infos[img_id]).read()))

    def __str__(self):
        return str(self.root or self.zpath)


def fix_zip_offsets(zf):
    """macOS Archive Utility writes 32-bit (wrapped) local-header offsets for >4 GB zips.
    For every entry try offset + k * 2**32 and keep the one whose local header carries the same file name."""
    import struct
    f = zf.fp
    size = f.seek(0, 2)
    for zi in zf.infolist():
        name = zi.orig_filename.encode("utf-8") if zi.flag_bits & 0x800 else zi.orig_filename.encode("cp437", "replace")
        for k in range(4):
            off = (zi.header_offset & 0xFFFFFFFF) + (k << 32)
            if off + 30 > size:
                break
            f.seek(off)
            h = f.read(30)
            if h[:4] != b"PK\x03\x04":
                continue
            n = struct.unpack("<H", h[26:28])[0]
            if f.read(n) == name:
                zi.header_offset = off
                break
        if hasattr(zi, "_end_offset"):      # py>=3.12 overlap guard was computed from the wrong offsets
            zi._end_offset = None


def find_files(slug, pattern):
    import fnmatch
    hits = []
    for dirpath, dirnames, filenames in os.walk(INPUT):
        dirnames[:] = [d for d in dirnames if d not in ("images", "food-101") or slug in d]
        if slug in dirpath:
            hits += [Path(dirpath) / f for f in filenames if fnmatch.fnmatch(f, pattern)]
    return sorted(hits)


# ---------------------------------------------------------------- split (identical to split.py)
def split(seed, src, tr=0.70, te=0.20):
    classes = [l.strip() for l in src.meta("classes.txt").splitlines() if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in src.meta(name).splitlines():
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ---------------------------------------------------------------- data
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.35, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.2, 0.2, 0.2),
    T.ToTensor(), T.Normalize(MEAN, STD)])
test_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


class Food(Dataset):
    def __init__(self, src, items, tf):
        self.src, self.items, self.tf = src, items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_id, y = self.items[i]
        im = self.src.open_image(img_id)
        im.draft("RGB", (320, 320))          # fast JPEG decode at reduced size
        return self.tf(im.convert("RGB")), y


def loader(ds, train, bs):
    return DataLoader(ds, batch_size=bs, shuffle=train, num_workers=WORKERS,
                      pin_memory=True, drop_last=train, persistent_workers=False,
                      prefetch_factor=4)


# ---------------------------------------------------------------- model
class AmpWrap(nn.Module):
    """autocast inside forward so it also applies in DataParallel replicas."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.net(x)


def build_model(num_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def run_epoch(model, dl, opt, sched, scaler, crit):
    model.train()
    t = time.time(); n = 0; correct = 0; loss_sum = 0.0
    for x, y in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        out = model(x)
        loss = crit(out.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        n += y.numel(); correct += (out.argmax(1) == y).sum().item(); loss_sum += loss.item() * y.numel()
    torch.cuda.synchronize()
    return time.time() - t, loss_sum / n, correct / n


@torch.no_grad()
def evaluate(model, dl):
    model.eval(); correct = n = 0
    for x, y in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        out = model(x)
        correct += (out.argmax(1).cpu() == y).sum().item(); n += y.numel()
    return correct / n


def make_opt(model, lr, steps, warmup):
    params_bn = [p for n_, p in model.named_parameters() if p.ndim <= 1]
    params_w = [p for n_, p in model.named_parameters() if p.ndim > 1]
    opt = torch.optim.SGD([{"params": params_w, "weight_decay": 5e-5},
                           {"params": params_bn, "weight_decay": 0}],
                          lr=lr, momentum=0.9, nesterov=True)
    def f(s):
        if s < warmup:
            return (s + 1) / warmup
        p = (s - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + torch.cos(torch.tensor(p * 3.14159265))).item()
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


# ---------------------------------------------------------------- main
def main():
    ngpu = torch.cuda.device_count()
    log(f"torch {torch.__version__} | GPU count = {ngpu} |",
        [torch.cuda.get_device_name(i) for i in range(ngpu)])
    if ngpu == 0:
        raise SystemExit("No GPU - enable GPU T4 x2")
    torch.backends.cudnn.benchmark = True

    t_src = time.time(); root = FoodSource()
    log(f"Food-101 source: {root} ({time.time() - t_src:.0f}s to open)")
    classes = sorted(l.strip() for l in root.meta("classes.txt").splitlines() if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, root, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)}")
    (OUT / "train.txt").write_text("\n".join(train_ids))
    (OUT / "test.txt").write_text("\n".join(test_ids))
    to_items = lambda ids: [(i, cidx[i.split('/')[0]]) for i in ids]
    test_dl = loader(Food(root, to_items(test_ids), test_tf), False, 256)

    ckpts = find_files(CKPT_SLUG, "model.pt")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler()

    if not ckpts:
        # ------------------------------------------------ FIRST RUN
        log("No checkpoint found -> first run (ImageNet-pretrained ResNet-50)")
        net = build_model(len(classes), True).cuda().to(memory_format=torch.channels_last)
        items = to_items(train_ids)
        gbs = BATCH_PER_GPU * ngpu
        steps_per_epoch_2 = len(items) // gbs
        steps_per_epoch_1 = len(items) // BATCH_PER_GPU
        total = steps_per_epoch_1 + steps_per_epoch_2 * (FIRST_EPOCHS - 1)
        opt, sched = make_opt(net, 0.1 * gbs / 256, total, steps_per_epoch_1)
        ds = Food(root, items, train_tf)
        epoch_times = {}

        # epoch 1 on a single GPU
        m1 = AmpWrap(net)
        dt, l, a = run_epoch(m1, loader(ds, True, BATCH_PER_GPU), opt, sched, scaler, crit)
        epoch_times["1gpu_epoch_sec"] = round(dt, 1)
        log(f"epoch 1/{FIRST_EPOCHS} [1 GPU]  time={dt:.1f}s loss={l:.3f} train_acc={a:.3f}")

        # remaining epochs on all GPUs
        model = nn.DataParallel(AmpWrap(net)) if ngpu > 1 else AmpWrap(net)
        dl = loader(ds, True, gbs)
        t2 = []
        for ep in range(2, FIRST_EPOCHS + 1):
            dt, l, a = run_epoch(model, dl, opt, sched, scaler, crit)
            t2.append(dt)
            log(f"epoch {ep}/{FIRST_EPOCHS} [{ngpu} GPU] time={dt:.1f}s loss={l:.3f} train_acc={a:.3f}")
            if ep % 5 == 0 and ep != FIRST_EPOCHS:
                log(f"   test acc = {evaluate(model, test_dl):.4f}")
        epoch_times[f"{ngpu}gpu_epoch_sec"] = round(sum(t2) / len(t2), 1)
        acc = evaluate(model, test_dl)
        meta = {"trained_on_batch": "none", "model_version": "initial",
                "gpus": ngpu, "train_minutes": None}
    else:
        # ------------------------------------------------ RETRAIN
        ck = torch.load(ckpts[0], map_location="cpu")
        log("Checkpoint found:", ckpts[0])
        prev = {}
        pm = ckpts[0].parent / "metrics.json"
        if pm.exists():
            prev = json.load(open(pm))
        log("previous metrics:", prev)
        net = build_model(len(classes), False)
        net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
        net = net.cuda().to(memory_format=torch.channels_last)

        batches = find_files(BATCH_SLUG, "*.csv")
        if not batches:
            raise SystemExit("No batch csv found in batch dataset")
        bfile = max(batches, key=lambda p: p.stat().st_mtime) if len(batches) > 1 else batches[0]
        batch_name = bfile.stem
        new_items = []
        with open(bfile) as f:
            for r in csv.DictReader(f):
                iid, lab = r["image_id"].strip(), r["label"].strip()
                if lab in cidx and root.has(iid):
                    new_items.append((iid, cidx[lab]))
        log(f"batch {batch_name}: {len(new_items)} usable rows")
        rnd = random.Random()
        extra = to_items(rnd.sample(train_ids, RETRAIN_EXTRA))
        items = new_items + extra
        ds = Food(root, items, train_tf)
        gbs = BATCH_PER_GPU * ngpu
        model = nn.DataParallel(AmpWrap(net)) if ngpu > 1 else AmpWrap(net)
        dl = loader(ds, True, gbs)
        steps = len(dl) * RETRAIN_EPOCHS
        opt, sched = make_opt(net, 0.004 * gbs / 256, steps, len(dl) // 2)
        for ep in range(1, RETRAIN_EPOCHS + 1):
            dt, l, a = run_epoch(model, dl, opt, sched, scaler, crit)
            log(f"retrain epoch {ep}/{RETRAIN_EPOCHS} [{ngpu} GPU] time={dt:.1f}s loss={l:.3f} train_acc={a:.3f}")
        acc = evaluate(model, test_dl)
        epoch_times = prev.get("epoch_times", {})
        meta = {"trained_on_batch": batch_name,
                "model_version": prev.get("model_version", "initial"),
                "gpus": prev.get("gpus", 2), "train_minutes": prev.get("train_minutes")}

    kaggle_minutes = round((time.time() - T0) / 60, 1)
    if meta["train_minutes"] is None:
        meta["train_minutes"] = kaggle_minutes
    metrics = {
        "accuracy": round(acc, 4),
        "model_version": meta["model_version"],
        "trained_on_batch": meta["trained_on_batch"],
        "gpus": meta["gpus"],
        "train_minutes": meta["train_minutes"],
        "student_id": STUDENT_ID,
        "this_run_minutes": kaggle_minutes,
        "this_run_gpus": ngpu,
        "epoch_times": epoch_times,
        "arch": "resnet50",
    }
    sd = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    torch.save({"state_dict": sd, "classes": classes, "arch": "resnet50"}, OUT / "model.pt")
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    log("TEST TOP-1 ACCURACY:", metrics["accuracy"])
    log("metrics.json:", json.dumps(metrics))


if __name__ == "__main__":
    main()

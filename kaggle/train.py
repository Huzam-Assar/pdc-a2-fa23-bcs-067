"""Food-101 trainer for PDC Assignment-2 (FA23-BCS-067, Muhammad Huzam Assar).

Runs as a Kaggle script kernel on GPU T4 x2 (pushed with `kaggle kernels push -p kaggle/`).

Two cases:
  * First run  (checkpoint dataset has no model.pt): ImageNet-pretrained ResNet-50,
    trained on all of train.txt for EPOCHS epochs. Epoch 1 runs on ONE GPU and the
    remaining epochs on TWO GPUs (DataParallel), so the 1-GPU vs 2-GPU epoch time
    comes out of the same run.
  * Later runs (checkpoint dataset has model.pt): load it and train 5 more epochs on
    the new batch rows + 30,000 random train.txt images.

Data path (keeps the GPUs busy on a 4-vCPU Kaggle VM): Food-101 is read from its zip on local
disk, every image is decoded once into a uint8 cache (train: Resize 256 + CenterCrop 240,
test: Resize 256 + CenterCrop 224 - the same preprocessing as the web app), and the random
resized crop / flip augmentation runs on the GPU.

Writes /kaggle/working/model.pt and /kaggle/working/metrics.json.
Accuracy = top-1 on test.txt (never trained on).
"""
import csv, io, json, math, multiprocessing as mp, os, random, shutil, sys, time, zipfile
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as Fn
from PIL import Image
import torchvision
from torchvision.transforms import functional as TF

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
SMOKE = False                     # tiny CPU self-test (used only to check the code path)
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


# ---------------------------------------------------------------- image cache (decode once)
TRAIN_CACHE, TEST_RES = 240, 224
_W = {}


def _init_worker(src):
    _W["src"] = src


def _cache_chunk(args):
    path, shape, start, ids, size = args
    mm = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    src = _W["src"]
    for j, iid in enumerate(ids):
        im = src.open_image(iid).convert("RGB")
        im = TF.center_crop(TF.resize(im, 256), size)       # identical to the app's Resize(256)+CenterCrop
        mm[start + j] = np.asarray(im, dtype=np.uint8)
    mm.flush()
    return len(ids)


def build_cache(src, ids, size, name):
    t = time.time()
    path = f"/tmp/cache_{name}.u8"
    shape = (len(ids), size, size, 3)
    np.memmap(path, dtype=np.uint8, mode="w+", shape=shape).flush()
    chunk = 256
    tasks = [(path, shape, i, ids[i:i + chunk], size) for i in range(0, len(ids), chunk)]
    with mp.get_context("fork").Pool(WORKERS, initializer=_init_worker, initargs=(src,)) as pool:
        for _ in pool.imap_unordered(_cache_chunk, tasks):
            pass
    mm = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    log(f"cached {len(ids)} {name} images at {size}px in {time.time() - t:.0f}s")
    return torch.from_numpy(mm)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def gpu_random_resized_crop(x, out, scale=(0.35, 1.0), ratio=(3 / 4, 4 / 3)):
    """Per-sample RandomResizedCrop + horizontal flip, done on the GPU with one affine grid."""
    B, dev = x.shape[0], x.device
    area = torch.empty(B, device=dev).uniform_(*scale)
    r = torch.exp(torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1])))
    sx = torch.sqrt(area * r).clamp(max=1.0)
    sy = torch.sqrt(area / r).clamp(max=1.0)
    tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - sx)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - sy)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = sx * flip, tx, sy, ty
    grid = Fn.affine_grid(theta, (B, x.shape[1], out, out), align_corners=False)
    return Fn.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def prep(xb, train, dev):
    x = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
    if train:
        x = gpu_random_resized_crop(x, TEST_RES)
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return x.contiguous(memory_format=torch.channels_last)


def batches(X, Y, bs, train):
    """Gather + pin the next batches in a background thread while the GPUs work on the current one."""
    import queue, threading
    q = queue.Queue(maxsize=4)
    done = object()

    def work():
        for item in _batches(X, Y, bs, train):
            q.put(item)
        q.put(done)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is done:
            return
        yield item


def _batches(X, Y, bs, train):
    n = len(X)
    order = torch.randperm(n) if train else torch.arange(n)
    stop = n - n % bs if train and n >= bs else n
    for i in range(0, stop, bs):
        idx = order[i:i + bs]
        if not train:
            xb = X[int(idx[0]):int(idx[-1]) + 1]
        else:
            xb = X[idx.sort().values]
            idx = idx.sort().values
        xb = xb.pin_memory() if DEV.type == "cuda" else xb
        yield xb, Y[idx]


# ---------------------------------------------------------------- model
class AmpWrap(nn.Module):
    """autocast inside forward so it also applies in DataParallel replicas."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            return self.net(x)


def build_model(num_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def run_epoch(model, X, Y, bs, opt, sched, scaler, crit):
    model.train()
    t = time.time(); n = 0; correct = 0; loss_sum = 0.0
    for xb, yb in batches(X, Y, bs, True):
        x = prep(xb, True, DEV)
        y = yb.to(DEV, non_blocking=True)
        out = model(x)
        loss = crit(out.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        n += y.numel(); correct += (out.argmax(1) == y).sum().item(); loss_sum += loss.item() * y.numel()
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - t, loss_sum / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def evaluate(model, X, Y):
    model.eval(); correct = 0
    for xb, yb in batches(X, Y, 256, False):
        out = model(prep(xb, False, DEV))
        correct += (out.argmax(1).cpu() == yb).sum().item()
    return correct / len(Y)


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
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


# ---------------------------------------------------------------- main
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    ngpu = torch.cuda.device_count()
    log(f"torch {torch.__version__} | GPU count = {ngpu} |",
        [torch.cuda.get_device_name(i) for i in range(ngpu)], "| CPUs =", os.cpu_count())
    if ngpu == 0 and not SMOKE:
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
    if SMOKE:
        rnd = random.Random(0); train_ids = rnd.sample(train_ids, 512); test_ids = rnd.sample(test_ids, 256)
    labels = lambda ids: torch.tensor([cidx[i.split("/")[0]] for i in ids])
    Xte, Yte = build_cache(root, test_ids, TEST_RES, "test"), labels(test_ids)

    ckpts = find_files(CKPT_SLUG, "model.pt")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    G = max(ngpu, 1)

    if not ckpts:
        # ------------------------------------------------ FIRST RUN
        log("No checkpoint found -> first run (ImageNet-pretrained ResNet-50)")
        net = build_model(len(classes), not SMOKE).to(DEV).to(memory_format=torch.channels_last)
        X, Y = build_cache(root, train_ids, TRAIN_CACHE, "train"), labels(train_ids)
        epochs = 2 if SMOKE else FIRST_EPOCHS
        gbs = BATCH_PER_GPU * G
        spe1, spe2 = len(X) // BATCH_PER_GPU, len(X) // gbs
        opt, sched = make_opt(net, 0.1 * gbs / 256, spe1 + spe2 * (epochs - 1), spe1)
        epoch_times = {}

        # epoch 1 on a single GPU
        dt, l, a = run_epoch(AmpWrap(net), X, Y, BATCH_PER_GPU, opt, sched, scaler, crit)
        epoch_times["1gpu_epoch_sec"] = round(dt, 1)
        log(f"epoch 1/{epochs} [1 GPU] time={dt:.1f}s loss={l:.3f} train_acc={a:.3f}")

        # remaining epochs on all GPUs (data parallel)
        model = nn.DataParallel(AmpWrap(net)) if ngpu > 1 else AmpWrap(net)
        t2 = []
        for ep in range(2, epochs + 1):
            dt, l, a = run_epoch(model, X, Y, gbs, opt, sched, scaler, crit)
            t2.append(dt)
            log(f"epoch {ep}/{epochs} [{G} GPU] time={dt:.1f}s loss={l:.3f} train_acc={a:.3f}")
            if ep % 5 == 0 and ep != epochs:
                log(f"   test acc = {evaluate(model, Xte, Yte):.4f}")
        epoch_times[f"{G}gpu_epoch_sec"] = round(sum(t2) / len(t2), 1)
        acc = evaluate(model, Xte, Yte)
        meta = {"trained_on_batch": "none", "model_version": "initial", "gpus": ngpu, "train_minutes": None}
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
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
        net = net.to(DEV).to(memory_format=torch.channels_last)

        batches_csv = find_files(BATCH_SLUG, "*.csv")
        if not batches_csv:
            raise SystemExit("No batch csv found in batch dataset")
        bfile = max(batches_csv, key=lambda p: p.stat().st_mtime)
        batch_name = bfile.stem
        new_ids, new_y = [], []
        with open(bfile) as f:
            for r in csv.DictReader(f):
                iid, lab = r["image_id"].strip(), r["label"].strip()
                if lab in cidx and root.has(iid):
                    new_ids.append(iid); new_y.append(cidx[lab])
        log(f"batch {batch_name}: {len(new_ids)} usable rows")
        extra = random.Random().sample(train_ids, 64 if SMOKE else RETRAIN_EXTRA)
        ids = new_ids + extra
        X = build_cache(root, ids, TRAIN_CACHE, "retrain")
        Y = torch.tensor(new_y + [cidx[i.split("/")[0]] for i in extra])
        gbs = BATCH_PER_GPU * G
        model = nn.DataParallel(AmpWrap(net)) if ngpu > 1 else AmpWrap(net)
        epochs = 1 if SMOKE else RETRAIN_EPOCHS
        spe = len(X) // gbs
        opt, sched = make_opt(net, 0.004 * gbs / 256, spe * epochs, spe // 2)
        for ep in range(1, epochs + 1):
            dt, l, a = run_epoch(model, X, Y, gbs, opt, sched, scaler, crit)
            log(f"retrain epoch {ep}/{epochs} [{G} GPU] time={dt:.1f}s loss={l:.3f} train_acc={a:.3f}")
        acc = evaluate(model, Xte, Yte)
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

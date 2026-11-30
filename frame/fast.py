"""
fast.py - a fast in-memory data loader for training scripts (import it: `from frame import fast`).

Why it exists: the first agent-written scripts needed about 55 s per epoch, the project's own baseline needs about 6 s on this Mac.
The reasons, read from the two finished runs:
  1. NO DEVICE SELECTION. The scripts never called `.to(device)`, so PyTorch trained on the processor (CPU) although this Mac has a
     graphics chip PyTorch can use ("mps"). `fast.get_device()` picks it.
  2. They trained on all 77,000 tiles per epoch where the baseline uses 20,000, and kept the tiles on the CPU, batch by batch.
     Here the whole research set is moved to the device ONCE (it is only ~210 MB) and batches are cut there.
  3. Augmentation on the processor (per-sample python loops). Here flips and colour jitter run as one tensor operation per batch.

Typical use inside a training script (the example below is the whole data path):
    device = fast.get_device()
    data = fast.load(args.data, groups_file, holdout_rank=0, device=device, max_train=20000)
    model = MyNet().to(device)
    for epoch in range(1, epochs + 1):
        for x, y in fast.train_batches(data, batch_size=256, flips=True, jitter=0.2):
            ...                                   # x: float N x 3 x 28 x 28 (normalised) on the device, y: int64
        val_acc = fast.accuracy(model, data.val_x, data.val_y)
        imit_acc = fast.accuracy(model, data.imit_x, data.imit_y)
HANDOVER: predict.py must preprocess exactly like training; use `from frame import fast` there too:
    x = fast.prepare_numpy(images)          # images: uint8 N x 28 x 28 x 3 numpy array
Only the research file is read; nothing here knows the exam file.
"""
import numpy as np
import torch

MEAN = (0.7, 0.55, 0.7)         # rough tile colour mean / spread so inputs are about -2..2 (the exact values do not matter)
STD = (0.2, 0.25, 0.2)


def get_device():
    """'mps' (the Mac's graphics chip) if present, else 'cuda', else 'cpu'. The CPU is about 8-10 times slower for these networks."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ResearchData:
    """The research tiles split the way every run is judged. x tensors are uint8 N x 3 x 28 x 28 on the device, y int64."""
    def __init__(self, **fields):
        self.__dict__.update(fields)


def _to_device_images(images_nhwc, device):
    return torch.from_numpy(np.ascontiguousarray(images_nhwc)).permute(0, 3, 1, 2).contiguous().to(device)


def load(data_path, groups_file, holdout_rank=0, device=None, max_train=None, seed=0):
    """Load the research .npz once and split it:
       train = training-part tiles outside the held-out staining group, val = validation-part tiles outside it,
       imit  = ALL tiles of the held-out staining group (the stand-in for a new hospital).
       holdout_rank 0 = the most different group, 1 = the second most different, ..."""
    device = device or get_device()
    archive = np.load(data_path)
    images = np.concatenate([archive["train_images"], archive["val_images"]])
    labels = np.concatenate([archive["train_labels"], archive["val_labels"]]).ravel().astype(np.int64)
    n_train = len(archive["train_images"])
    groups = np.load(groups_file)
    group_of_tile, ranking = groups["group"], list(groups["ranking"])
    held = ranking[holdout_rank] if np.isscalar(holdout_rank) else [ranking[r] for r in holdout_rank]
    imitation = np.isin(group_of_tile, held)
    is_part_train = np.arange(len(images)) < n_train
    train_idx = np.where(is_part_train & ~imitation)[0]
    if max_train:
        train_idx = np.random.RandomState(seed).permutation(train_idx)[:max_train]
    val_idx = np.where(~is_part_train & ~imitation)[0]
    imit_idx = np.where(imitation)[0]
    pack = lambda idx: (_to_device_images(images[idx], device), torch.from_numpy(labels[idx]).to(device))
    train_x, train_y = pack(train_idx)
    val_x, val_y = pack(val_idx)
    imit_x, imit_y = pack(imit_idx)
    return ResearchData(device=device, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, imit_x=imit_x, imit_y=imit_y,
                        train_index=train_idx, val_index=val_idx, imit_index=imit_idx, group_of_tile=group_of_tile,
                        held_groups=[int(g) for g in np.atleast_1d(held)])


def prepare(x_uint8):
    """uint8 N x 3 x H x W (on the device) -> normalised float."""
    mean = torch.tensor(MEAN, device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - mean) / std


def train_batches(data, batch_size=256, flips=True, jitter=0.0, seed=None):
    """One epoch of shuffled batches (x float, y int64), cut on the device. flips: random horizontal/vertical flip per batch
    (histology has no 'up'); jitter: random per-tile colour scale and shift of that size (imitates other staining)."""
    n = len(data.train_x)
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    order = torch.randperm(n, generator=generator).to(data.device)
    for start in range(0, n - batch_size + 1, batch_size):
        idx = order[start:start + batch_size]
        x = prepare(data.train_x[idx])
        if flips:
            if torch.rand(1).item() < 0.5:
                x = x.flip(3)
            if torch.rand(1).item() < 0.5:
                x = x.flip(2)
        if jitter:
            scale = 1 + jitter * (torch.rand(len(idx), 3, 1, 1, device=x.device) * 2 - 1)
            shift = jitter * (torch.rand(len(idx), 3, 1, 1, device=x.device) * 2 - 1)
            x = x * scale + shift
        yield x, data.train_y[idx]


def prepare_numpy(images_nhwc):
    """For handover/predict.py (CPU, numpy in): uint8 N x H x W x 3 array -> the SAME normalised float tensor N x 3 x H x W that training used.
    A predict() that scales the tiles differently from training gives garbage on the exam (it happened in the first rehearsal)."""
    x = torch.from_numpy(np.ascontiguousarray(images_nhwc)).permute(0, 3, 1, 2).contiguous()
    return prepare(x)


@torch.no_grad()
def predict(model, x_uint8, batch=2048):
    """Class probabilities (numpy, N x 9) for uint8 tiles on the device."""
    model.eval()
    out = [torch.softmax(model(prepare(x_uint8[i:i + batch])), dim=1).cpu() for i in range(0, len(x_uint8), batch)]
    return torch.cat(out).numpy()


def accuracy(model, x_uint8, y):
    return float((predict(model, x_uint8).argmax(1) == y.cpu().numpy()).mean())

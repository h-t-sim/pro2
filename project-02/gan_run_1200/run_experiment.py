"""Run the assignment cells in memory and keep this experiment's outputs together."""
import json
import os
import sys
from pathlib import Path

import torch


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


stage = Path(__file__).resolve().parent
root = stage.parent
os.chdir(root)
os.environ["MPLBACKEND"] = "Agg"
torch.set_num_threads(6)
cells = json.loads((root / "assignment_02.ipynb").read_text(encoding="utf-8"))["cells"]
resume = stage / "training_resume.pt"
context = {"stage": stage, "resume": resume, "save_checkpoint": save_checkpoint}
for index, cell in enumerate(cells):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    source = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
    if index == 2:
        source = source.replace('ROOT / "train", ROOT / "sample", ROOT / "result"',
                                'stage / "train", stage / "sample", stage / "result"')
    if index == 17:
        start_loop = "for epoch in range(1, NUM_EPOCHS + 1):"
        restore = """
start_epoch = 1
if resume.exists():
    saved = torch.load(resume, weights_only=True, map_location="cpu")
    generator.load_state_dict(saved["generator"])
    discriminator.load_state_dict(saved["discriminator"])
    optimizer_g.load_state_dict(saved["optimizer_g"])
    optimizer_d.load_state_dict(saved["optimizer_d"])
    progress, history, fixed_z = saved["progress"], saved["history"], saved["fixed_z"].to(device)
    torch.set_rng_state(saved["rng"])
    start_epoch = saved["epoch"] + 1
    print("Resuming at epoch", start_epoch, flush=True)
"""
        source = source.replace(start_loop, restore + start_loop.replace("range(1,", "range(start_epoch,"))
        checkpoint = """
    if epoch % 50 == 0:
        save_checkpoint(resume, dict(epoch=epoch, generator=generator.state_dict(),
            discriminator=discriminator.state_dict(), optimizer_g=optimizer_g.state_dict(),
            optimizer_d=optimizer_d.state_dict(), history=history, progress=progress,
            fixed_z=fixed_z.cpu(), rng=torch.get_rng_state()))
"""
        source = source.replace("\ntorch.save(", checkpoint + "\ntorch.save(")
    if index == 26:
        break
    exec(compile(source, f"<assignment cell {index}>", "exec"), context)
    if index == 2:
        sys.path.insert(0, str(stage / "code"))

import result
from myinfo import get_info

# Match the previous 21.25 evaluation, including the random seed and batch size.
generator = context["generator"].eval()
device = context["device"]
real = result.get_dataset("test").images
z = torch.randn(len(real), generator.latent_dim, generator=torch.Generator().manual_seed(result.SEED))
metric = result.FrechetInceptionDistance(device=device)
metric.model.to(memory_format=torch.channels_last)
fid_checkpoint = stage / "fid_progress.pt"
if fid_checkpoint.exists():
    metric.load_state_dict(torch.load(fid_checkpoint, weights_only=True))
with torch.inference_mode():
    for offset in range(int(metric.num_real_images), len(real), 12):
        real_batch = real[offset:offset+12].to(device)
        fake_batch = generator(z[offset:offset+12].to(device))
        assert real_batch.shape == fake_batch.shape
        for images, is_real in ((real_batch, True), (fake_batch, False)):
            metric.update(result._to_rgb(images).contiguous(memory_format=torch.channels_last), is_real=is_real)
        count = offset + len(real_batch)
        if count % 300 == 0 or count == len(real):
            save_checkpoint(fid_checkpoint, metric.state_dict())
            print(f"Evaluated {count}/{len(real)} pairs", flush=True)
    assert int(metric.num_real_images) == int(metric.num_fake_images) == 5000
    score = {"fid": metric.compute().item()}
result.RESULT_DIR = stage / "result"
print(score, result.save(score, get_info()), flush=True)
fid_checkpoint.unlink(missing_ok=True)
resume.unlink(missing_ok=True)

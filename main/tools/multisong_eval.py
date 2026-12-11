from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


SONG_PATTERN = re.compile(
    r"^(song_(?P<number>\d{3}))_mixture\.(?:wav|flac)$",
    re.IGNORECASE,
)
MVSEP_TO_MODEL_STEM = {"vocals": "vocals", "instrum": "other"}
OUTPUT_FORMATS = {
    "wav": ("WAV", "FLOAT"),
    "flac": ("FLAC", "PCM_24"),
}
DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "sample_rate": 44_100,
    "n_fft": 2048,
    "hop_length": 512,
    "win_length": 2048,
    "segment_samples": 529_200,
    "dim": 256,
    "depth": 16,
    "num_heads": 8,
    "ffn_mult": 8.0 / 3.0,
    "drop_path": 0.0,
    "use_checkpoint": False,
    "architecture": "bs124_rope_transformer",
}


@dataclass(frozen=True)
class Mixture:
    number: int
    prefix: str
    path: Path


def discover_mixtures(dataset_dir: Path, expected_songs: int) -> list[Mixture]:
    """Find and validate the official ``song_NNN_mixture`` files."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    by_number: dict[int, Mixture] = {}
    for path in dataset_dir.rglob("*"):
        if not path.is_file():
            continue
        match = SONG_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        number = int(match.group("number"))
        if number in by_number:
            raise ValueError(
                f"Duplicate song_{number:03d}_mixture files: "
                f"{by_number[number].path} and {path}"
            )
        by_number[number] = Mixture(number=number, prefix=f"song_{number:03d}", path=path)

    mixtures = sorted(by_number.values(), key=lambda item: item.number)
    if len(mixtures) != expected_songs:
        raise ValueError(
            f"Expected {expected_songs} files named song_NNN_mixture.wav/.flac "
            f"under {dataset_dir}, found {len(mixtures)}."
        )
    return mixtures


def expected_archive_names(
    mixtures: Sequence[Mixture], stems: Sequence[str], extension: str
) -> set[str]:
    return {
        f"{mixture.prefix}_{stem}.{extension}"
        for mixture in mixtures
        for stem in stems
    }


def validate_archive(
    archive_path: Path,
    mixtures: Sequence[Mixture],
    stems: Sequence[str],
    extension: str,
) -> None:
    """Reject missing, extra, duplicate, or nested submission entries."""
    expected = expected_archive_names(mixtures, stems, extension)
    with zipfile.ZipFile(archive_path, "r") as archive:
        names = archive.namelist()
        bad_paths = [name for name in names if Path(name).name != name]
        if bad_paths:
            raise RuntimeError(f"Archive contains nested paths: {bad_paths[:3]}")
        if len(names) != len(set(names)):
            raise RuntimeError(f"Archive contains duplicate entries: {archive_path}")
        actual = set(names)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise RuntimeError(f"Invalid archive; missing={missing[:3]}, extra={extra[:3]}")
        bad_entry = archive.testzip()
        if bad_entry is not None:
            raise RuntimeError(f"Corrupt ZIP entry: {bad_entry}")


def load_mvsep_module() -> tuple[Any, Path, Path]:
    """Import the sibling or parent ``mvsep.py`` module."""
    evaluator_dir = Path(__file__).resolve().parent
    candidates = (evaluator_dir / "mvsep.py", evaluator_dir.parent / "mvsep.py")
    model_script = next((path for path in candidates if path.is_file()), None)
    if model_script is None:
        searched = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Could not locate mvsep.py. Searched: {searched}")

    model_script = model_script.resolve()
    main_dir = model_script.parent
    if str(main_dir) not in sys.path:
        sys.path.insert(0, str(main_dir))

    import mvsep  # pylint: disable=import-outside-toplevel

    return mvsep, main_dir, model_script


def resolve_checkpoint(args: argparse.Namespace, main_dir: Path, mvsep: Any) -> Path:
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint}")
        return checkpoint

    found = (
        mvsep.find_latest_checkpoint(str(main_dir / "ckpts"))
        if args.latest
        else mvsep.find_best_checkpoint(str(main_dir / "best_ckpts"))
    )
    if found is None:
        kind = "latest ckpts checkpoint" if args.latest else "best checkpoint"
        raise FileNotFoundError(f"Could not find the {kind}. Pass its path with --checkpoint.")
    return Path(found).resolve()


def load_model(args: argparse.Namespace) -> tuple[Any, Any, Any, Path, Path]:
    """Load the separator module and inference checkpoint."""
    mvsep, main_dir, model_script = load_mvsep_module()
    if tuple(mvsep.STEMS) != ("vocals", "other"):
        raise RuntimeError(
            "This tool expects mvsep.STEMS to be ('vocals', 'other'); got "
            f"{tuple(mvsep.STEMS)!r}. Update the MVSEP submission mapping first."
        )

    checkpoint = resolve_checkpoint(args, main_dir, mvsep)
    torch = mvsep.torch
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)

    config = dict(DEFAULT_MODEL_CONFIG)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model_config"), dict):
        saved = ckpt["model_config"]
        config.update({k: saved[k] for k in config if k in saved})
    config["use_checkpoint"] = False

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device if args.device is not None else default_device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            print("CUDA device lacks BF16 support; falling back to FP16.")
            args.precision = "fp16"
    elif args.precision != "fp32":
        print(f"{device.type.upper()} inference uses FP32; ignoring --precision={args.precision}.")
        args.precision = "fp32"

    model = mvsep.StemSeparator(config)
    state = (
        ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        if isinstance(ckpt, dict)
        else ckpt
    )
    model.load_state_dict(mvsep.clean_state_dict(state))
    del ckpt, state

    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"{mvsep.NUM_BANDS}-band RoPE Transformer "
        f"(depth={config['depth']}, dim={config['dim']}) "
        f"parameters: {param_count / 1e6:.2f}M"
    )
    model.to(device).eval()
    if args.compile:
        model.encoder.compile_layers(mode="default")
    return mvsep, model, device, checkpoint, model_script


def temporary_archive_path(output_dir: Path) -> Path:
    handle = tempfile.NamedTemporaryFile(
        dir=output_dir,
        prefix=".multisong_",
        suffix=".zip.tmp",
        delete=False,
    )
    handle.close()
    return Path(handle.name)


def write_prediction(
    archive: zipfile.ZipFile,
    prediction: Any,
    sample_rate: int,
    entry_name: str,
    extension: str,
    temporary_dir: Path,
    soundfile: Any,
) -> None:
    format_name, subtype = OUTPUT_FORMATS[extension]
    temporary = tempfile.NamedTemporaryFile(
        dir=temporary_dir,
        suffix=f".{extension}",
        delete=False,
    )
    temporary_path = Path(temporary.name)
    temporary.close()
    try:
        soundfile.write(
            temporary_path,
            prediction.detach().float().cpu().numpy().T,
            sample_rate,
            format=format_name,
            subtype=subtype,
        )
        archive.write(temporary_path, arcname=entry_name)
    finally:
        temporary_path.unlink(missing_ok=True)


def process_dataset(args: argparse.Namespace) -> Path:
    mixtures = discover_mixtures(args.dataset_dir, args.expected_songs)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    final_path = output_dir / f"{args.archive_prefix}.zip"
    if final_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to replace existing archive: {final_path}. "
            "Pass --overwrite to replace it."
        )

    mvsep, model, device, checkpoint, model_script = load_model(args)
    config = model.config
    sample_rate = config["sample_rate"]
    if args.segment_seconds is None:
        chunk_size = int(config["segment_samples"])
        segment_seconds = chunk_size / sample_rate
    else:
        segment_seconds = args.segment_seconds
        chunk_size = int(round(segment_seconds * sample_rate))
    overlap_seconds = (
        0.50 * segment_seconds if args.overlap_seconds is None else args.overlap_seconds
    )
    overlap = int(round(overlap_seconds * sample_rate))
    if chunk_size < config["win_length"]:
        raise ValueError("--segment-seconds is too short for the checkpoint STFT window.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("--overlap-seconds must be non-negative and shorter than the segment.")

    print(f"Dataset: {len(mixtures)} mixtures from {args.dataset_dir.resolve()}")
    print(f"Model script: {model_script}")
    print(f"Checkpoint: {checkpoint}")
    print(
        f"Inference: device={device}, precision={args.precision}, "
        f"segment={segment_seconds:g}s, overlap={overlap_seconds:g}s, "
        f"compile={args.compile}"
    )
    print(f"Output stems: {', '.join(args.stems)}")

    temporary_archive = temporary_archive_path(output_dir)
    temporary_audio_dir = Path(tempfile.gettempdir())
    try:
        with zipfile.ZipFile(
            temporary_archive,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            for mixture in mvsep.tqdm(mixtures, desc="Multisong"):
                audio = mvsep.load_stereo(str(mixture.path), sample_rate)
                predictions = mvsep.separate_tensor(
                    model,
                    audio,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    device=device,
                    precision=args.precision,
                    show_progress=False,
                )
                by_model_stem = dict(zip(mvsep.STEMS, predictions))
                selected: dict[str, Any] = {}
                for mvsep_stem in args.stems:
                    prediction = by_model_stem[MVSEP_TO_MODEL_STEM[mvsep_stem]]
                    if not mvsep.torch.isfinite(prediction).all():
                        raise RuntimeError(
                            f"Non-finite samples in {mixture.path} ({mvsep_stem})."
                        )
                    selected[mvsep_stem] = prediction.detach().float().cpu()
                del by_model_stem, predictions, audio

                for mvsep_stem, cpu_prediction in selected.items():
                    write_prediction(
                        archive,
                        cpu_prediction,
                        sample_rate,
                        f"{mixture.prefix}_{mvsep_stem}.{args.format}",
                        args.format,
                        temporary_audio_dir,
                        mvsep.sf,
                    )
                del selected

        validate_archive(
            temporary_archive,
            mixtures,
            stems=args.stems,
            extension=args.format,
        )
        os.replace(temporary_archive, final_path)
    except BaseException:
        temporary_archive.unlink(missing_ok=True)
        raise

    return final_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Process the official MVSEP Multisong mixtures and create one flat "
            "ZIP containing all selected leaderboard stems."
        )
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Extracted dataset directory containing song_NNN_mixture.wav/.flac files.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint to evaluate (default: highest-SDR checkpoint in best_ckpts).",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Use the latest ckpts/checkpoint_step_*.pt instead of best_ckpts.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--archive-prefix", default="multisong")
    parser.add_argument(
        "--stems",
        nargs="+",
        choices=tuple(MVSEP_TO_MODEL_STEM),
        default=list(MVSEP_TO_MODEL_STEM),
        help="Include these stems in the archive (default: vocals instrum).",
    )
    parser.add_argument(
        "--format",
        choices=tuple(OUTPUT_FORMATS),
        default="flac",
        help=(
            "Output format inside the ZIP (default: flac). FLAC uses lossless "
            "compression after quantizing to PCM_24; WAV/FLOAT preserves "
            "unquantized model output."
        ),
    )
    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=None,
        help="Sliding-window segment length in seconds (default: checkpoint segment_samples, or 12.0s).",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=None,
        help="Sliding-window overlap in seconds (default: 0.50 * segment length).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile encoder layers with torch.compile.",
    )
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default=None, help="Torch device, for example cuda or cpu.")
    parser.add_argument(
        "--expected-songs",
        type=int,
        default=100,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.expected_songs <= 0:
        raise ValueError("--expected-songs must be positive.")
    if args.segment_seconds is not None and args.segment_seconds <= 0.0:
        raise ValueError("--segment-seconds must be positive.")
    if args.overlap_seconds is not None and args.overlap_seconds < 0.0:
        raise ValueError("--overlap-seconds cannot be negative.")
    if (
        args.segment_seconds is not None
        and args.overlap_seconds is not None
        and args.overlap_seconds >= args.segment_seconds
    ):
        raise ValueError("--overlap-seconds must be smaller than --segment-seconds.")
    if len(args.stems) != len(set(args.stems)):
        raise ValueError("--stems cannot contain duplicates.")

    output_path = process_dataset(args)
    print(f"Created {output_path} ({output_path.stat().st_size / (1024**3):.2f} GiB)")


if __name__ == "__main__":
    main()

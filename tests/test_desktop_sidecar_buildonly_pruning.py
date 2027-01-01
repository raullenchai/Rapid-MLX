import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SIDECAR_BUILD = ROOT / "apps" / "rapid-mac" / "scripts" / "build-sidecar.sh"


def test_torch_and_its_exclusive_dependencies_are_removed() -> None:
    script = SIDECAR_BUILD.read_text()
    removals = re.findall(r"^rm -rf \\\n(?:[^\n]*\\\n)*[^\n]*", script, re.M)
    torch_removals = [block for block in removals if '/torch"' in block]

    assert len(torch_removals) == 1
    for package in ("torch", "torchvision", "sympy", "mpmath", "networkx"):
        assert f'"$STAGE/site-packages/{package}"' in torch_removals[0]
        assert f'"$STAGE/site-packages/"{package}-*.dist-info' in torch_removals[0]
    for package in ("torchgen", "functorch", "isympy.py"):
        assert f'"$STAGE/site-packages/{package}"' in torch_removals[0]
    # Metadata, trimming and the import smoke must all see the shipped set.
    assert script.index(torch_removals[0]) < script.index(
        "check-sidecar-distributions.py"
    )
    assert 'find_spec("torch") is None' in script


def test_packages_nothing_imports_are_removed_before_the_import_smoke() -> None:
    script = SIDECAR_BUILD.read_text()
    removals = re.findall(r"^rm -rf \\\n(?:[^\n]*\\\n)*[^\n]*", script, re.M)
    unused = [block for block in removals if '/hf_transfer"' in block]

    assert len(unused) == 1
    for path in (
        "setuptools",
        "_distutils_hack",
        "distutils-precedence.pth",
        "pyparsing",
        "dateutil",
        "six.py",
    ):
        assert f'"$STAGE/site-packages/{path}"' in unused[0]
    for package in ("hf_transfer", "setuptools", "pyparsing", "python_dateutil", "six"):
        assert f'"$STAGE/site-packages/"{package}-*.dist-info' in unused[0]
    smoke = (
        'for unused in ("hf_transfer", "setuptools", "pyparsing", "dateutil", "six", '
        '"scipy"):'
    )
    assert script.index(unused[0]) < script.index(smoke)


def test_image_processors_stay_reachable_without_torch() -> None:
    script = SIDECAR_BUILD.read_text()
    patch = script.index("(TorchvisionBackend)")

    # Patch the source before it is compiled and dropped, and refuse to build
    # when the upstream rule no longer matches.
    assert patch < script.index('"$STAGE/python/bin/python3.12" -m compileall')
    assert "if source.count(old) != 1:" in script
    assert "transformers.AutoImageProcessor.from_pretrained\n" in script
    assert '"SmolVLM", "Idefics2", "Idefics3"' in script


def test_torch_model_files_go_but_media_processors_stay() -> None:
    script = SIDECAR_BUILD.read_text()
    models = 'find "$STAGE/site-packages/transformers/models"'
    torch_only, processors = (
        models + part.split("-print -delete")[0] for part in script.split(models)[1:]
    )

    # No family is exempt: without PyTorch none of these files can load.
    assert '-name "modeling_*.py" -o -name "modular_*.py"' in torch_only
    assert '-not -path "*/transformers/models/auto/*"' in torch_only
    assert "PRUNE_ARGS" not in torch_only
    # The processors of every family mlx-vlm serves are kept (#312).
    assert '"${PRUNE_ARGS[@]}"' in processors
    assert '-name "image_processing_*.py"' in processors
    assert "modeling_" not in processors


def test_build_payload_pruning_precedes_compileall() -> None:
    script = SIDECAR_BUILD.read_text()
    compileall = script.index('"$STAGE/python/bin/python3.12" -m compileall')

    assert script.index('"$STAGE/site-packages/torch"') < compileall
    assert script.index('"$STAGE/site-packages/matplotlib"') < compileall


def test_arm64_thinning_runs_after_inventory_before_counting_and_signing() -> None:
    script = SIDECAR_BUILD.read_text()
    inventory = script.index(
        '"$STAGE/python/bin/python3.12" "$ENGINE_ROOT/scripts/sidecar_macho_inventory.py" "$STAGE" "$MACHOS_LIST"'
    )
    thinning = script.index('lipo "$f" -thin arm64 -output "$f.thin.$$"')
    count = script.index('MACHO_COUNT="$(wc -l')
    skip_codesign = script.index('if [ "$SKIP_CODESIGN" = "1" ]; then', inventory)
    signing = script.index('echo "==> codesigning')

    assert inventory < thinning < count < skip_codesign < signing
    assert 'done < "$MACHOS_LIST"' in script[thinning:count]
    assert 'echo "==> thinned $THINNED_COUNT multi-arch Mach-Os to arm64"' in script


def test_arm64_thinning_fails_closed_and_preserves_modes() -> None:
    script = SIDECAR_BUILD.read_text()
    thinning = script.split("THINNED_COUNT=0", 1)[1].split('MACHO_COUNT="$(wc -l', 1)[0]

    assert 'if ! arches="$(lipo -archs "$f")"; then' in thinning
    assert 'if [ "${#MACHO_ARCHS[@]}" -gt 1 ]; then' in thinning
    assert '*" arm64 "*)' in thinning
    assert "ERR: multi-arch Mach-O lacks arm64:" in thinning
    assert "ERR: lipo could not inspect" in thinning
    assert "ERR: could not thin Mach-O to arm64:" in thinning
    assert "exit 1" in thinning
    assert "stat -f '%Lp' \"$f\"" in thinning
    assert thinning.index('chmod "$mode" "$f.thin.$$"') < thinning.index(
        'mv "$f.thin.$$" "$f"'
    )


def test_audio_resampling_is_moved_off_scipy_before_scipy_goes(tmp_path) -> None:
    script = SIDECAR_BUILD.read_text()
    removal = script.index('rm -rf "$STAGE/site-packages/scipy" ')
    patch = script[:removal].rsplit("<<'PY'\n", 1)[1].split("\nPY\n")[0]
    resample = tmp_path / "mlx_audio/resample.py"
    phi4 = tmp_path / "mlx_vlm/models/phi4mm/processing_phi4mm.py"
    resample.parent.mkdir(parents=True)
    phi4.parent.mkdir(parents=True)

    def run() -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-c", patch, str(tmp_path)], capture_output=True, text=True
        )

    resample.write_text("from scipy import signal\n")
    phi4.write_text(
        "    import scipy.signal\n    scipy.signal.resample_poly(wav, 2, 1)\n" * 3
    )
    assert run().returncode == 0
    assert "scipy" not in resample.read_text() + phi4.read_text()

    resample.write_text("import scipy.signal\n")
    refused = run()
    assert refused.returncode != 0
    assert "mlx_audio/resample.py uses SciPy differently" in refused.stderr
    assert removal < script.index('"$STAGE/python/bin/python3.12" -m compileall')

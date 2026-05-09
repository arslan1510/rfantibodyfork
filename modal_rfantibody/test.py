"""Smoke test for the Modal RFantibody endpoint.

Uses the bundled example PDB files (rsv_site3 antigen, hu-4D5-8_Fv framework).

Usage:
    python modal_rfantibody/test.py <BASE_URL> [--no-pipeline] [--designs N]

    BASE_URL  Deployed Modal URL, e.g. https://<ws>--rfantibody-inference-api.modal.run
              Defaults to http://localhost:8000 for local dev.

Workflow:
    1. GET  /health
    2. POST /rfdiffusion  (n=2 designs, fast settings)
    3. POST /proteinmpnn  (1 sequence per structure)
    4. POST /rf2          (3 recycles)
    5. POST /pipeline     (full end-to-end, n=1 design)
"""

import json
import sys
import time
from pathlib import Path

import httpx

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
args = sys.argv[1:]
BASE_URL = next((a for a in args if a.startswith("http")), "http://localhost:8000").rstrip("/")
SKIP_PIPELINE = "--no-pipeline" in args
N_DESIGNS = int(next((args[i + 1] for i, a in enumerate(args) if a == "--designs"), "2"))

# ---------------------------------------------------------------------------
# Example inputs (bundled in the repo)
# ---------------------------------------------------------------------------
EXAMPLE_DIR = Path(__file__).parent.parent / "scripts" / "examples" / "example_inputs"
TARGET_PDB = (EXAMPLE_DIR / "rsv_site3.pdb").read_text()
FRAMEWORK_PDB = (EXAMPLE_DIR / "hu-4D5-8_Fv.pdb").read_text()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _req(method: str, path: str, **kwargs) -> httpx.Response:
    url = f"{BASE_URL}{path}"
    with httpx.Client(timeout=kwargs.pop("timeout", 3600), follow_redirects=True) as http:
        resp = getattr(http, method)(url, **kwargs)
    return resp


def _ok(resp: httpx.Response, label: str) -> dict:
    if resp.status_code != 200:
        print(f"ERROR [{label}] {resp.status_code}:\n{resp.text[:2000]}")
        sys.exit(1)
    return resp.json()


def _save(data: dict, name: str) -> Path:
    out_base = Path(__file__).parent / "test_output"
    run_idx = 1
    while (out_base / f"run{run_idx}").exists():
        run_idx += 1
    out_dir = out_base / f"run{run_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(data, indent=2))
    print(f"  saved → {out_dir}/{name}.json")
    return out_dir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_health() -> None:
    print("\n=== GET /health ===")
    resp = _req("get", "/health", timeout=15)
    data = _ok(resp, "health")
    print("  response:", data)


def test_rfdiffusion(n: int = N_DESIGNS) -> str:
    """Run RFdiffusion and return the quiver string."""
    print(f"\n=== POST /rfdiffusion (n={n}, fast settings) ===")
    payload = {
        "target_pdb": TARGET_PDB,
        "framework_pdb": FRAMEWORK_PDB,
        "num_designs": n,
        "design_loops": "H1:,H2:,H3:,L1:,L2:,L3:",
        # Fast settings for smoke test
        "diffuser_t": 20,
        "final_step": 1,
        "no_trajectory": True,
    }
    print(f"  target={len(TARGET_PDB)} chars  framework={len(FRAMEWORK_PDB)} chars")
    print("  Waiting for GPU container + inference (cold start ~5-10 min)…")
    t0 = time.time()
    resp = _req("post", "/rfdiffusion", json=payload)
    elapsed = time.time() - t0

    data = _ok(resp, "rfdiffusion")
    n_designs = data.get("n_designs", 0)
    print(f"  n_designs={n_designs}  elapsed={elapsed:.1f}s (model={data.get('elapsed_s')}s)")

    if not data.get("quiver"):
        print("  ERROR: empty quiver in response")
        sys.exit(1)

    out_dir = _save({"meta": {k: v for k, v in data.items() if k != "quiver"}}, "rfdiffusion")
    (out_dir / "designs.qv").write_text(data["quiver"])
    print(f"  saved quiver → {out_dir}/designs.qv")

    return data["quiver"]


def test_proteinmpnn(quiver: str) -> str:
    """Run ProteinMPNN on the given quiver and return the output quiver."""
    print("\n=== POST /proteinmpnn ===")
    payload = {
        "input_quiver": quiver,
        "loops": "H1,H2,H3,L1,L2,L3",
        "seqs_per_struct": 1,
        "temperature": 0.1,
        "omit_aas": "CX",
    }
    t0 = time.time()
    resp = _req("post", "/proteinmpnn", json=payload)
    elapsed = time.time() - t0

    data = _ok(resp, "proteinmpnn")
    print(f"  n_sequences={data.get('n_sequences')}  elapsed={elapsed:.1f}s (model={data.get('elapsed_s')}s)")

    out_dir = _save({"meta": {k: v for k, v in data.items() if k != "quiver"}}, "proteinmpnn")
    (out_dir / "sequences.qv").write_text(data["quiver"])
    print(f"  saved quiver → {out_dir}/sequences.qv")

    return data["quiver"]


def test_rf2(quiver: str) -> dict:
    """Run RF2 scoring on the given quiver."""
    print("\n=== POST /rf2 (3 recycles) ===")
    payload = {
        "input_quiver": quiver,
        "num_recycles": 3,
        "seed": 42,
        "hotspot_show_prop": 0.1,
    }
    t0 = time.time()
    resp = _req("post", "/rf2", json=payload)
    elapsed = time.time() - t0

    data = _ok(resp, "rf2")
    designs = data.get("designs", [])
    print(f"  n_scored={data.get('n_scored')}  elapsed={elapsed:.1f}s (model={data.get('elapsed_s')}s)")

    for i, d in enumerate(designs[:3]):
        print(f"  design {i}: tag={d['tag']}  scores={d.get('scores', 'n/a')[:80] if d.get('scores') else 'n/a'}")

    out_dir = _save({"meta": {k: v for k, v in data.items() if k not in ("quiver", "designs")}}, "rf2")
    (out_dir / "scored.qv").write_text(data["quiver"])
    for d in designs:
        (out_dir / f"{d['tag']}.pdb").write_text(d["pdb"])
    print(f"  saved {len(designs)} PDB(s) → {out_dir}/")

    return data


def test_pipeline() -> None:
    """Run full end-to-end pipeline."""
    print("\n=== POST /pipeline (n=1, end-to-end) ===")
    payload = {
        "target_pdb": TARGET_PDB,
        "framework_pdb": FRAMEWORK_PDB,
        "num_designs": 1,
        "design_loops": "H1:,H2:,H3:,L1:,L2:,L3:",
        "diffuser_t": 20,
        "final_step": 1,
        "loops": "H1,H2,H3,L1,L2,L3",
        "seqs_per_struct": 1,
        "temperature": 0.1,
        "omit_aas": "CX",
        "num_recycles": 3,
        "seed": 42,
        "hotspot_show_prop": 0.1,
    }
    print("  Waiting for full pipeline (~10-30 min on cold start)…")
    t0 = time.time()
    resp = _req("post", "/pipeline", json=payload)
    elapsed = time.time() - t0

    data = _ok(resp, "pipeline")
    designs = data.get("designs", [])
    print(
        f"  n_generated={data.get('n_designs_generated')} "
        f"n_sequences={data.get('n_sequences_designed')} "
        f"n_scored={data.get('n_scored')}  "
        f"elapsed={elapsed:.1f}s (model={data.get('elapsed_s')}s)"
    )
    for i, d in enumerate(designs):
        print(f"  design {i}: tag={d['tag']}  scores={d.get('scores', 'n/a')[:80] if d.get('scores') else 'n/a'}")

    out_dir = _save({"meta": {k: v for k, v in data.items() if k not in ("quiver", "designs")}}, "pipeline")
    (out_dir / "pipeline_final.qv").write_text(data["quiver"])
    for d in designs:
        (out_dir / f"{d['tag']}.pdb").write_text(d["pdb"])
    print(f"  saved {len(designs)} PDB(s) → {out_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_health()

    # Individual stage smoke test
    rfd_quiver = test_rfdiffusion(n=N_DESIGNS)
    mpnn_quiver = test_proteinmpnn(rfd_quiver)
    test_rf2(mpnn_quiver)

    # Full pipeline
    if not SKIP_PIPELINE:
        test_pipeline()
    else:
        print("\n[skipping /pipeline test — pass without --no-pipeline to enable]")

    print("\nAll tests passed.")

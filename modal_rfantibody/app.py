"""
RFantibody Modal Inference Endpoint

POST /rfdiffusion  Antibody structure generation via RFdiffusion
POST /proteinmpnn  CDR sequence design via ProteinMPNN
POST /rf2          Structure prediction/scoring via RF2
POST /pipeline     Full three-stage pipeline
GET  /health       Health check

Deploy: modal deploy modal_rfantibody/app.py
"""

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import modal
from pydantic import BaseModel, Field

APP_NAME = "rfantibody-inference"
RFANTIBODY_SRC = "/rfantibody"
WEIGHTS_PATH = "/vol/weights"

weights_vol = modal.Volume.from_name("rfantibody-weights", create_if_missing=True)

WEIGHT_URLS: Dict[str, str] = {
    "RFdiffusion_Ab.pt": "https://files.ipd.uw.edu/pub/RFantibody/RFdiffusion_Ab.pt",
    "ProteinMPNN_v48_noise_0.2.pt": "https://files.ipd.uw.edu/pub/RFantibody/ProteinMPNN_v48_noise_0.2.pt",
    "RF2_ab.pt": "https://files.ipd.uw.edu/pub/RFantibody/RF2_ab.pt",
    "RFab_noframework-nosidechains-5-10-23_trainingparamsadded.pt": (
        "https://zenodo.org/records/17488258/files/"
        "RFab_noframework-nosidechains-5-10-23_trainingparamsadded.pt?download=1"
    ),
}


# CUDA 11.8 + Python 3.10 are hard requirements for torch-2.3 and DGL cu118.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04",
        add_python="3.10",
    )
    .entrypoint([])
    .apt_install("git", "g++", "gcc", "libc6-dev", "make", "wget")
    # PyTorch must come first so later pip installs see the correct CUDA build.
    .pip_install(
        "torch==2.3.1",
        "torchvision",
        "torchaudio",
        extra_index_url="https://download.pytorch.org/whl/cu118",
    )
    # DGL does not publish a generic cu118 wheel on PyPI; use the direct URL
    # pinned in pyproject.toml's [tool.uv.sources].
    .pip_install(
        "https://data.dgl.ai/wheels/torch-2.3/cu118/dgl-2.4.0%2Bcu118-cp310-cp310-manylinux1_x86_64.whl"
    )
    # Copy the whole project so scripts/, config/, include/ are all present.
    .add_local_dir(
        local_path="/home/aleph/Desktop/agentic/rfantibodyfork",
        remote_path=RFANTIBODY_SRC,
        copy=True,
    )
    .run_commands(
        # SE3Transformer is bundled under include/ and is not on PyPI.
        f"pip install {RFANTIBODY_SRC}/include/SE3Transformer",
        # Remaining runtime deps (torch/dgl already installed above).
        (
            "pip install e3nn opt-einsum pyrsistent icecream hydra-core "
            "'biotite>=0.38.0' 'click>=8' pandas 'numpy>=1,<2' "
            "torch-utils 'cuda-python==11.8'"
        ),
        # Install the rfantibody package itself without re-resolving deps.
        f"pip install -e {RFANTIBODY_SRC} --no-deps",
        "pip install 'fastapi[standard]' httpx",
    )
    .env({
        "RFANTIBODY_ROOT": RFANTIBODY_SRC,
        "RFANTIBODY_WEIGHTS": WEIGHTS_PATH,
        "RFANTIBODY_SCRIPTS": f"{RFANTIBODY_SRC}/scripts",
    })
)


def _download_weights() -> None:
    """Download all four model weight files into the weights volume."""
    import urllib.request

    dest = Path(WEIGHTS_PATH)
    dest.mkdir(parents=True, exist_ok=True)

    for fname, url in WEIGHT_URLS.items():
        out = dest / fname
        if out.exists():
            print(f"  cached {out} ({out.stat().st_size // 1_000_000} MB)")
            continue
        print(f"  downloading {url}")
        try:
            urllib.request.urlretrieve(url, str(out))  # noqa: S310
            print(f"  saved {out} ({out.stat().st_size // 1_000_000} MB)")
        except Exception as exc:
            raise RuntimeError(f"Failed to download {fname}: {exc}") from exc

    weights_vol.commit()
    print("All weights cached.")


image = image.run_function(
    _download_weights,
    volumes={WEIGHTS_PATH: weights_vol},
    timeout=3600,
)

app = modal.App(APP_NAME, image=image)


class RFdiffusionRequest(BaseModel):
    target_pdb: str = Field(..., description="PDB file content for the antigen target")
    framework_pdb: str = Field(..., description="PDB file content for the antibody framework scaffold")
    num_designs: int = Field(10, ge=1, le=200)
    design_loops: str = Field(
        "H1:,H2:,H3:,L1:,L2:,L3:",
        description="Loops to design with optional length ranges, e.g. 'H3:5-13,L3:'",
    )
    hotspots: Optional[str] = Field(
        None,
        description="Comma-separated hotspot residues on target, e.g. 'A100,A105,A110'",
    )
    diffuser_t: int = Field(50, ge=1, le=200, description="Number of diffusion timesteps")
    final_step: int = Field(1, ge=1, description="Final diffusion step")
    no_trajectory: bool = Field(True, description="Disable trajectory output (saves disk)")
    extra: List[str] = Field(default_factory=list, description="Extra Hydra overrides")


class RFdiffusionResponse(BaseModel):
    quiver: str = Field(..., description="Quiver file content containing all designs")
    n_designs: int
    elapsed_s: float


class ProteinMPNNRequest(BaseModel):
    input_quiver: str = Field(..., description="Quiver file content from RFdiffusion")
    loops: str = Field("H1,H2,H3,L1,L2,L3", description="CDR loops to redesign")
    seqs_per_struct: int = Field(1, ge=1, le=100, description="Sequences per structure")
    temperature: float = Field(0.1, gt=0.0, le=1.0, description="Sampling temperature")
    omit_aas: str = Field("CX", description="Amino acids to exclude from design")
    augment_eps: Optional[float] = Field(None, description="Backbone noise augmentation")


class ProteinMPNNResponse(BaseModel):
    quiver: str = Field(..., description="Quiver file content with designed sequences")
    n_sequences: int
    elapsed_s: float


class RF2Request(BaseModel):
    input_quiver: str = Field(..., description="Quiver file content from ProteinMPNN")
    num_recycles: int = Field(10, ge=1, le=20, description="RF2 recycling iterations")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    hotspot_show_prop: float = Field(0.1, ge=0.0, le=1.0)


class DesignResult(BaseModel):
    tag: str
    pdb: str
    scores: Optional[str] = None


class RF2Response(BaseModel):
    quiver: str = Field(..., description="Scored Quiver file content")
    designs: List[DesignResult]
    n_scored: int
    elapsed_s: float


class PipelineRequest(BaseModel):
    # RFdiffusion inputs
    target_pdb: str = Field(..., description="PDB file content for the antigen target")
    framework_pdb: str = Field(..., description="PDB file content for the antibody scaffold")
    num_designs: int = Field(10, ge=1, le=200)
    design_loops: str = Field("H1:,H2:,H3:,L1:,L2:,L3:")
    hotspots: Optional[str] = None
    diffuser_t: int = Field(50, ge=1, le=200)
    final_step: int = Field(1, ge=1)
    rfdiffusion_extra: List[str] = Field(default_factory=list)
    # ProteinMPNN inputs
    loops: str = Field("H1,H2,H3,L1,L2,L3")
    seqs_per_struct: int = Field(1, ge=1, le=100)
    temperature: float = Field(0.1, gt=0.0, le=1.0)
    omit_aas: str = Field("CX")
    augment_eps: Optional[float] = None
    # RF2 inputs
    num_recycles: int = Field(10, ge=1, le=20)
    seed: Optional[int] = None
    hotspot_show_prop: float = Field(0.1, ge=0.0, le=1.0)


class PipelineResponse(BaseModel):
    designs: List[DesignResult]
    quiver: str = Field(..., description="Final scored Quiver file content")
    n_designs_generated: int
    n_sequences_designed: int
    n_scored: int
    elapsed_s: float


@app.cls(
    # A100-40GB (sm_80) and A10G (sm_86) are both Ampere — fully supported by
    # PyTorch 2.3.1+cu118 and DGL 2.4.0+cu118 compiled wheels.
    # L4 (sm_89/Ada) carries risk that the DGL cu118 wheel lacks sm_89 kernels.
    gpu=["A100-40GB", "A10G"],
    volumes={WEIGHTS_PATH: weights_vol},
    timeout=3600,
    image=image,
)
@modal.concurrent(max_inputs=1)
class RFantibodyRunner:

    @modal.enter()
    def setup(self) -> None:
        expected = [
            "RFdiffusion_Ab.pt",
            "ProteinMPNN_v48_noise_0.2.pt",
            "RF2_ab.pt",
        ]
        weights = Path(WEIGHTS_PATH)
        for fname in expected:
            ckpt = weights / fname
            if not ckpt.exists():
                raise RuntimeError(
                    f"Missing weight file: {ckpt}. "
                    "Run `modal deploy modal_rfantibody/app.py` to download weights."
                )
            print(f"[setup] {ckpt.name} ({ckpt.stat().st_size // 1_000_000} MB)")



    def _run(self, cmd: list, label: str) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "RFANTIBODY_ROOT": RFANTIBODY_SRC,
            "RFANTIBODY_WEIGHTS": WEIGHTS_PATH,
            "RFANTIBODY_SCRIPTS": f"{RFANTIBODY_SRC}/scripts",
        }
        print(f"[{label}] {' '.join(cmd)}")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            cwd=RFANTIBODY_SRC,
        )
        if proc.stdout:
            print(f"[{label}/stdout]\n{proc.stdout[-4000:]}")
        if proc.stderr:
            print(f"[{label}/stderr]\n{proc.stderr[-4000:]}")
        if proc.returncode != 0:
            raise RuntimeError(
                f"{label} exited {proc.returncode}\n"
                f"STDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
            )
        return proc

    @staticmethod
    def _parse_quiver(qv_path: Path) -> List[DesignResult]:
        """Parse a quiver file into a list of DesignResult objects."""
        results: List[DesignResult] = []
        current_tag: Optional[str] = None
        current_lines: List[str] = []
        current_score: Optional[str] = None

        with open(qv_path) as fh:
            for line in fh:
                if line.startswith("QV_TAG"):
                    if current_tag is not None:
                        results.append(DesignResult(
                            tag=current_tag,
                            pdb="".join(current_lines).strip(),
                            scores=current_score,
                        ))
                    current_tag = "".join(line.split()[1:])
                    current_lines = []
                    current_score = None
                elif line.startswith("QV_SCORE"):
                    parts = line.split(None, 2)
                    if len(parts) >= 3:
                        current_score = parts[2].strip()
                else:
                    if current_tag is not None:
                        current_lines.append(line)

        if current_tag is not None:
            results.append(DesignResult(
                tag=current_tag,
                pdb="".join(current_lines).strip(),
                scores=current_score,
            ))

        return results


    @modal.method()
    def run_rfdiffusion(self, payload: dict) -> dict:
        t0 = time.time()
        script = f"{RFANTIBODY_SRC}/scripts/rfdiffusion_inference.py"
        weights = f"{WEIGHTS_PATH}/RFdiffusion_Ab.pt"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            target_pdb = tmp / "target.pdb"
            framework_pdb = tmp / "framework.pdb"
            out_qv = tmp / "designs.qv"

            target_pdb.write_text(payload["target_pdb"])
            framework_pdb.write_text(payload["framework_pdb"])

            design_loops = payload.get("design_loops", "H1:,H2:,H3:,L1:,L2:,L3:")
            loops_list = [lp.strip() for lp in design_loops.split(",")]

            cmd = [
                "python", script,
                "--config-name", "antibody",
                f"antibody.target_pdb={target_pdb}",
                f"antibody.framework_pdb={framework_pdb}",
                f"inference.quiver={out_qv}",
                f"inference.num_designs={payload.get('num_designs', 10)}",
                f"antibody.design_loops=[{','.join(loops_list)}]",
                f"diffuser.T={payload.get('diffuser_t', 50)}",
                f"inference.final_step={payload.get('final_step', 1)}",
                f"inference.ckpt_override_path={weights}",
            ]

            hotspots = payload.get("hotspots")
            if hotspots:
                hotspot_list = [h.strip() for h in hotspots.split(",")]
                cmd.append(f"ppi.hotspot_res=[{','.join(hotspot_list)}]")

            if payload.get("no_trajectory", True):
                cmd.append("inference.write_trajectory=False")

            for override in payload.get("extra", []):
                cmd.append(override)

            self._run(cmd, "rfdiffusion")

            if not out_qv.exists():
                raise RuntimeError(f"RFdiffusion produced no output quiver at {out_qv}")

            quiver_text = out_qv.read_text()
            n_designs = quiver_text.count("QV_TAG")

        return {
            "quiver": quiver_text,
            "n_designs": n_designs,
            "elapsed_s": round(time.time() - t0, 2),
        }

    @modal.method()
    def run_proteinmpnn(self, payload: dict) -> dict:
        t0 = time.time()
        script = f"{RFANTIBODY_SRC}/scripts/proteinmpnn_interface_design.py"
        weights = f"{WEIGHTS_PATH}/ProteinMPNN_v48_noise_0.2.pt"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_qv = tmp / "input.qv"
            out_qv = tmp / "sequences.qv"

            in_qv.write_text(payload["input_quiver"])

            cmd = [
                "python", script,
                "-quiver", str(in_qv),
                "-outquiver", str(out_qv),
                "-loop_string", payload.get("loops", "H1,H2,H3,L1,L2,L3"),
                "-seqs_per_struct", str(payload.get("seqs_per_struct", 1)),
                "-temperature", str(payload.get("temperature", 0.1)),
                "-omit_AAs", payload.get("omit_aas", "CX"),
                "-checkpoint_path", weights,
            ]

            augment_eps = payload.get("augment_eps")
            if augment_eps is not None:
                cmd.extend(["-augment_eps", str(augment_eps)])

            self._run(cmd, "proteinmpnn")

            if not out_qv.exists():
                raise RuntimeError(f"ProteinMPNN produced no output quiver at {out_qv}")

            quiver_text = out_qv.read_text()
            n_sequences = quiver_text.count("QV_TAG")

        return {
            "quiver": quiver_text,
            "n_sequences": n_sequences,
            "elapsed_s": round(time.time() - t0, 2),
        }

    @modal.method()
    def run_rf2(self, payload: dict) -> dict:
        t0 = time.time()
        script = f"{RFANTIBODY_SRC}/scripts/rf2_predict.py"
        weights = f"{WEIGHTS_PATH}/RF2_ab.pt"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_qv = tmp / "input.qv"
            out_qv = tmp / "scored.qv"

            in_qv.write_text(payload["input_quiver"])

            cmd = [
                "python", script,
                f"input.quiver={in_qv}",
                f"output.quiver={out_qv}",
                f"inference.num_recycles={payload.get('num_recycles', 10)}",
                f"inference.cautious=False",
                f"inference.hotspot_show_proportion={payload.get('hotspot_show_prop', 0.1)}",
                f"model.model_weights='{weights}'",
            ]

            seed = payload.get("seed")
            if seed is not None:
                cmd.append(f"+inference.seed={seed}")

            self._run(cmd, "rf2")

            if not out_qv.exists():
                raise RuntimeError(f"RF2 produced no output quiver at {out_qv}")

            quiver_text = out_qv.read_text()
            designs = self._parse_quiver(out_qv)

        return {
            "quiver": quiver_text,
            "designs": [d.model_dump() for d in designs],
            "n_scored": len(designs),
            "elapsed_s": round(time.time() - t0, 2),
        }

    @modal.method()
    def run_pipeline(self, payload: dict) -> dict:
        t0 = time.time()

        # Stage 1: RFdiffusion
        rfd_result = self.run_rfdiffusion.local({
            "target_pdb": payload["target_pdb"],
            "framework_pdb": payload["framework_pdb"],
            "num_designs": payload.get("num_designs", 10),
            "design_loops": payload.get("design_loops", "H1:,H2:,H3:,L1:,L2:,L3:"),
            "hotspots": payload.get("hotspots"),
            "diffuser_t": payload.get("diffuser_t", 50),
            "final_step": payload.get("final_step", 1),
            "no_trajectory": True,
            "extra": payload.get("rfdiffusion_extra", []),
        })
        print(f"[pipeline] rfdiffusion done: {rfd_result['n_designs']} designs")

        # Stage 2: ProteinMPNN
        mpnn_result = self.run_proteinmpnn.local({
            "input_quiver": rfd_result["quiver"],
            "loops": payload.get("loops", "H1,H2,H3,L1,L2,L3"),
            "seqs_per_struct": payload.get("seqs_per_struct", 1),
            "temperature": payload.get("temperature", 0.1),
            "omit_aas": payload.get("omit_aas", "CX"),
            "augment_eps": payload.get("augment_eps"),
        })
        print(f"[pipeline] proteinmpnn done: {mpnn_result['n_sequences']} sequences")

        # Stage 3: RF2
        rf2_result = self.run_rf2.local({
            "input_quiver": mpnn_result["quiver"],
            "num_recycles": payload.get("num_recycles", 10),
            "seed": payload.get("seed"),
            "hotspot_show_prop": payload.get("hotspot_show_prop", 0.1),
        })
        print(f"[pipeline] rf2 done: {rf2_result['n_scored']} scored structures")

        return {
            "designs": rf2_result["designs"],
            "quiver": rf2_result["quiver"],
            "n_designs_generated": rfd_result["n_designs"],
            "n_sequences_designed": mpnn_result["n_sequences"],
            "n_scored": rf2_result["n_scored"],
            "elapsed_s": round(time.time() - t0, 2),
        }


@app.function(image=image, timeout=3600)
@modal.asgi_app()
def api():
    from fastapi import FastAPI, HTTPException

    web_app = FastAPI(title="RFantibody Inference API", version="1.0.0")
    runner = RFantibodyRunner()

    @web_app.get("/health")
    async def health():
        return {"status": "ok", "app": APP_NAME}

    @web_app.post("/rfdiffusion", response_model=RFdiffusionResponse)
    async def rfdiffusion(body: RFdiffusionRequest):
        try:
            return await runner.run_rfdiffusion.remote.aio(body.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @web_app.post("/proteinmpnn", response_model=ProteinMPNNResponse)
    async def proteinmpnn(body: ProteinMPNNRequest):
        try:
            return await runner.run_proteinmpnn.remote.aio(body.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @web_app.post("/rf2", response_model=RF2Response)
    async def rf2(body: RF2Request):
        try:
            return await runner.run_rf2.remote.aio(body.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @web_app.post("/pipeline", response_model=PipelineResponse)
    async def pipeline(body: PipelineRequest):
        try:
            return await runner.run_pipeline.remote.aio(body.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return web_app

"""CellGemma: predicted expression of a cell after a perturbation.

CellGemma (Google DeepMind, ``google/cellgemma-e4b``, Apache-2.0) is a Gemma 4 language model
that reads a control cell as a ranked gene list plus a perturbation in text, and writes a
ranked list of signed genes (``+GENE`` up, ``-GENE`` down). The list is the residual from a
mean-shift baseline, which is the control cell plus one average shift per dataset. A small
per-dataset MLP, the expression decoder, turns the list into expression values.

``CellGemmaPredictor`` conforms to ``FoundationEncoder``: ``fit`` does nothing and ``transform``
maps a matrix of control cells to a matrix of the same shape. The output is in gene space,
not in a learned embedding space, so ``embedding_dim`` is the number of genes.

Input contract (from the model card): rows are pseudobulked raw counts, scaled to the library
size of the decoder's dataset, then ``log1p``. Gene names are HGNC symbols. A decoder does not
transfer to an assay with a different normalization.

The prompt template, the sampling settings and the decoder follow the model card:
https://huggingface.co/google/cellgemma-e4b
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from manylatents.algorithms.latent.foundation_encoder import FoundationEncoder

MODEL_ID = "google/cellgemma-e4b"

# The model was trained on fixed prompts. The model card says to use this preamble word for word.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
TURN_TEMPLATE = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
END_OF_TURN = "<turn|>"
# Decoder input: [is_up, rank, n_up, n_down] + a one-hot over 8 residual tasks. The released
# decoders are used with the last task, the residual from the dataset-wide mean shift.
_TASK_ONE_HOT = [0.0] * 7 + [1.0]


def cell_sentence(expression: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """The ``k`` highest expressed genes with expression above zero, highest first."""
    order = np.argsort(-expression, kind="stable")
    return " ".join(genes[i] for i in order[:k] if expression[i] > 0)


def perturbation_text(
    targets: Sequence[str], label: str, kg_sentences: Optional[dict] = None
) -> str:
    """One ``label: gene`` entry per target, each followed by its knowledge-graph sentence.

    A sentence in ``kg_sentences.json`` starts with the gene symbol. A target with no sentence
    is written as the bare symbol.
    """
    kg = kg_sentences or {}
    return "\n".join(f"{label}: {kg.get(t, t).strip()}" for t in targets)


def build_prompt(
    perturbation: str,
    control: np.ndarray,
    baseline: np.ndarray,
    genes: Sequence[str],
    k: int = 1000,
) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation}\n\n"
        f"Source: {cell_sentence(control, genes, k)}\n\n"
        f"Mean Global prediction: {cell_sentence(baseline, genes, k)}\n"
        "Target: "
    )


def parse_signed_genes(text: str, gene_to_idx: dict) -> tuple[List[int], List[int]]:
    """Indices of the up genes and of the down genes, in the order the model wrote them.

    Tokens that are not a known gene are dropped. Rank order is kept because the decoder reads it.
    """
    up, down = [], []
    for token in text.split():
        if len(token) < 2 or token[0] not in "+-":
            continue
        idx = gene_to_idx.get(token[1:].upper())
        if idx is not None:
            (up if token[0] == "+" else down).append(idx)
    return up, down


class ExpressionDecoder(nn.Module):
    """Per-gene MLP from (direction, rank, list sizes, task, baseline) to a residual.

    A negative output passes through ``baseline * (exp(x / baseline) - 1)``, so baseline plus
    residual is never below zero. The layer names match the released ``model.safetensors``.
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list = [self.bn0]
        width = input_dim + 1
        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, features: Tensor, baseline: Tensor) -> Tensor:
        eps = 1e-6
        base = baseline.view(-1, 1)
        x = self.mlp(torch.cat([features, base], dim=1))
        base_safe = base - torch.where(x >= 0, eps, -eps)
        negative = base_safe * (torch.exp((x / base_safe).clamp(max=self.max_exp_arg)) - 1.0)
        return torch.where(x > 0, x, negative) + eps


def residual_from_genes(
    up: Sequence[int], down: Sequence[int], baseline: np.ndarray, decoder: nn.Module
) -> np.ndarray:
    """Residual vector: decoder output at the listed genes, zero elsewhere."""
    residual = np.zeros_like(baseline, dtype=np.float32)
    if not up and not down:
        return residual
    features, indices = [], []
    for is_up, listed in ((1.0, up), (0.0, down)):
        for rank, idx in enumerate(listed):
            features.append([is_up, float(rank), float(len(up)), float(len(down))] + _TASK_ONE_HOT)
            indices.append(idx)
    with torch.no_grad():
        values = decoder(
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(baseline[indices], dtype=torch.float32),
        )
    # A gene listed twice keeps its last value, as in the model card's reference code.
    residual[indices] = values.cpu().numpy().ravel()
    return residual


class CellGemmaPredictor(FoundationEncoder):
    """Predict post-perturbation expression of control cells with CellGemma.

    Args:
        targets: Perturbed genes, for example ``["CEBPE", "RUNX1T1"]``. Each becomes one
            ``perturbation_label`` entry with its knowledge-graph sentence.
        perturbation_label: The field name seen in training: ``"Gene knockdown"`` for CRISPRi,
            ``"Gene activation"`` for CRISPRa.
        perturbation: Full perturbation text, used as it is in place of ``targets``. Use it for
            a small molecule (``Drug name:``, ``Drug SMILES:``, ``Concentration:`` lines).
        decoder: Name of the expression decoder, a folder under ``decoders/`` in the model
            repository (``norman``, ``k562``, ``tahoe``, ...). It also selects the mean shift.
        gene_names: Gene symbol of each input column. If None, read from the datamodule
            (``feature_names`` of its dataset).
        weights_path: Local copy of the model repository. If None, files come from the
            Hugging Face Hub. Compute nodes without internet need a local copy.
        output: ``"expression"`` for predicted expression, ``"delta"`` for predicted minus control.
        top_k: Number of genes in each cell sentence.
        temperature, max_new_tokens: Sampling settings. The defaults match the model card.
        do_sample: True samples, which is what the model card specifies and what the published
            scores were produced with. False decodes greedily, which makes a run reproducible
            and is the only way to compare two implementations on identical output. Note that
            batching still changes the result even when greedy: a batch pads to its longest
            prompt, and bfloat16 matrix products are not associative, so the same cell decoded
            in a batch of 2 and a batch of 6 can diverge. Hold `batch_size` fixed when comparing.
        batch_size: Prompts per ``generate`` call.
        device: Torch device.

        expected_library_size: the library size the rows were scaled to before ``log1p``, if
            known. The released files do not record it — it is per dataset in the report's
            Table M.4 (Norman 12,441; Tahoe 1,543) — so it cannot be checked unless given.
            Supplying it turns a silent mismatch into an error.
        validate_input: check that ``transform`` was handed log1p-scale pseudobulk rather than
            raw counts or a differently normalized matrix. ON by default because the failure is
            SILENT: measured on a synthetic cell, the model answered a nonsense cell sentence
            with 3 gene tokens instead of hundreds, and returned a near-empty prediction with no
            error. Set False only to feed something deliberately unusual.

            What it CANNOT catch, measured against real Norman counts: single cells passed
            without pooling. Their expressed-gene counts and library spread overlap those of
            pooled profiles, so no threshold separates them, and the only reliable guard is
            ``expected_library_size``, which detects the wrong scale but not the wrong unit.
            Getting the pooling right is the caller's, and a wrong unit degrades the prediction
            quietly rather than raising.

    After ``transform``, ``generations_`` holds the text that the model wrote for each row.
    Sampling is seeded with ``init_seed`` at the start of each ``transform``.
    """

    def __init__(
        self,
        targets: Optional[Sequence[str]] = None,
        perturbation_label: str = "Gene knockdown",
        perturbation: Optional[str] = None,
        decoder: str = "k562",
        gene_names: Optional[Sequence[str]] = None,
        weights_path: Optional[str] = None,
        model_id: str = MODEL_ID,
        output: str = "expression",
        top_k: int = 1000,
        temperature: float = 0.7,
        max_new_tokens: int = 8192,
        do_sample: bool = True,
        expected_library_size: Optional[float] = None,
        validate_input: bool = True,
        batch_size: int = 1,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__(device=device, **kwargs)
        if (targets is None) == (perturbation is None):
            raise ValueError("Give exactly one of `targets` and `perturbation`.")
        if output not in ("expression", "delta"):
            raise ValueError(f"output must be 'expression' or 'delta', got {output!r}.")
        self.targets = list(targets) if targets is not None else None
        self.perturbation_label = perturbation_label
        self.perturbation = perturbation
        self.decoder_name = decoder
        self.weights_path = weights_path
        self.model_id = model_id
        self.output = output
        self.top_k = top_k
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.expected_library_size = expected_library_size
        self.validate_input = validate_input
        self.batch_size = batch_size
        self._tokenizer = None
        self._decoder = None
        self._mean_delta: dict = {}
        self._kg: dict = {}
        self._genes: List[str] = []
        self._gene_to_idx: dict = {}
        self._mean_shift: Optional[np.ndarray] = None
        self._n_transforms = 0
        self.generations_: List[str] = []
        if gene_names is not None:
            self._set_genes(gene_names)

    # --- files ---

    def _file(self, name: str) -> str:
        if self.weights_path is not None:
            path = Path(self.weights_path) / name
            if not path.exists():
                raise FileNotFoundError(f"{name} is not in weights_path={self.weights_path}")
            return str(path)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(self.model_id, name)

    def _json(self, name: str):
        with open(self._file(name), encoding="utf-8") as handle:
            return json.load(handle)

    def _load_model(self) -> None:
        try:
            import safetensors.torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "CellGemmaPredictor needs transformers and safetensors. "
                "Install with: pip install 'manylatents-omics[cellgemma]'"
            ) from error

        source = self.weights_path or self.model_id
        self._tokenizer = AutoTokenizer.from_pretrained(source)
        self._tokenizer.padding_side = "left"  # prompts in a batch must end at the same position
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16)
        self._model = model.to(self.device).eval()

        prefix = f"decoders/{self.decoder_name}"
        config = self._json(f"{prefix}/config.json")
        decoder = ExpressionDecoder(config["input_dim"], config["hidden_dims"])
        decoder.load_state_dict(safetensors.torch.load_file(self._file(f"{prefix}/model.safetensors")))
        self._decoder = decoder.eval()
        self._mean_delta = {
            gene.upper(): float(value)
            for gene, value in self._json(f"{prefix}/mean_delta_global.json").items()
        }
        if self.targets is not None:
            self._kg = self._json("kg_sentences.json")
        self._mean_shift = None  # depends on the decoder, so it is rebuilt after a load

    # --- genes ---

    def _set_genes(self, gene_names: Sequence[str]) -> None:
        self._genes = [str(gene).upper() for gene in gene_names]
        self._gene_to_idx = {}
        for idx, gene in enumerate(self._genes):
            self._gene_to_idx.setdefault(gene, idx)
        self._embedding_dim = len(self._genes)
        self._mean_shift = None

    def _genes_from_datamodule(self) -> Optional[Sequence[str]]:
        for attribute in ("train_dataset", "dataset", "test_dataset"):
            names = getattr(getattr(self.datamodule, attribute, None), "feature_names", None)
            if names is not None:
                return names
        return None

    def _baseline(self, control: np.ndarray) -> np.ndarray:
        if self._mean_shift is None:
            # A gene with no entry in the decoder's mean shift gets a shift of zero.
            self._mean_shift = np.array(
                [self._mean_delta.get(gene, 0.0) for gene in self._genes], dtype=np.float32
            )
        return np.maximum(0.0, control + self._mean_shift)

    def _validate(self, controls: np.ndarray) -> None:
        """Reject input that is not log1p-scale pseudobulk. See `validate_input`."""
        problems = []
        if not np.isfinite(controls).all():
            problems.append("contains NaN or infinity")
        if controls.min() < 0:
            problems.append(f"has negative values (min {controls.min():.3g})")
        # log1p of a plausible library size tops out near 10; raw counts run far higher.
        if controls.max() > 25:
            problems.append(
                f"has a maximum of {controls.max():.3g}, too large for log1p values. "
                "Pass log1p of library-normalized counts, not raw counts"
            )
        expressed = (controls > 0).sum(axis=1)
        if expressed.max() == 0:
            problems.append("has no expressed genes")
        elif expressed.max() < 200:
            problems.append(
                f"has at most {int(expressed.max())} expressed genes per row, too few for a "
                "cell sentence of 1,000. Pseudobulk first, or check the gene alignment"
            )
        sizes = np.expm1(np.clip(controls, 0, 25)).sum(axis=1)
        if len(sizes) > 1 and sizes.min() > 0 and sizes.max() / sizes.min() > 10:
            problems.append(
                f"has library sizes spanning {sizes.min():.3g} to {sizes.max():.3g}; rows should "
                "be scaled to one library size before log1p"
            )
        if self.expected_library_size is not None and sizes.size:
            # Tight, because declaring the value is the caller asserting it. Loose bounds let
            # scanpy's default target_sum of 1e4 pass as Norman's 12,441, a ratio of 0.80.
            median = float(np.median(sizes))
            if not 0.9 <= median / self.expected_library_size <= 1.111:
                problems.append(
                    f"has a median library size of {median:.3g}, against the declared "
                    f"expected_library_size={self.expected_library_size:.3g}"
                )
        if problems:
            raise ValueError(
                "CellGemmaPredictor was handed input it cannot read: "
                + "; ".join(problems)
                + ". The model fails SILENTLY on malformed input, returning a near-empty "
                "prediction rather than an error, so this is checked up front. Expected: "
                "pseudobulked raw counts, scaled to one library size, then log1p, in the "
                "decoder's gene order. Pass validate_input=False to skip this."
            )

    # --- FoundationEncoder interface ---

    def _supports_batched_forward(self) -> bool:
        return True

    def _tokenize_batch(self, inputs: List[Any]) -> dict:
        controls = [np.asarray(row, dtype=np.float32).ravel() for row in inputs]
        baselines = [self._baseline(control) for control in controls]
        text = self.perturbation
        if text is None:
            text = perturbation_text(self.targets, self.perturbation_label, self._kg)
        prompts = [
            TURN_TEMPLATE.format(prompt=build_prompt(text, control, baseline, self._genes, self.top_k))
            for control, baseline in zip(controls, baselines)
        ]
        # The template already starts with <bos>.
        encoded = self._tokenizer(prompts, return_tensors="pt", add_special_tokens=False, padding=True)
        return {"encoded": encoded, "controls": controls, "baselines": baselines}

    def _extract_embeddings(self, batch: dict) -> Tensor:
        encoded = {key: value.to(self.device) for key, value in batch["encoded"].items()}
        end_of_turn = self._tokenizer.convert_tokens_to_ids(END_OF_TURN)
        # temperature is omitted when not sampling: transformers warns that it is unused, and
        # passing it alongside do_sample=False has meant different things across versions.
        sampling = (
            {"do_sample": True, "temperature": self.temperature}
            if self.do_sample
            else {"do_sample": False}
        )
        generated = self._model.generate(
            **encoded,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=[self._tokenizer.eos_token_id, end_of_turn],
            **sampling,
        )
        n_prompt = encoded["input_ids"].shape[1]
        texts = self._tokenizer.batch_decode(generated[:, n_prompt:], skip_special_tokens=True)
        rows = []
        for text, control, baseline in zip(texts, batch["controls"], batch["baselines"]):
            up, down = parse_signed_genes(text, self._gene_to_idx)
            predicted = baseline + residual_from_genes(up, down, baseline, self._decoder)
            # The decoder's activation guarantees baseline + residual >= 0 in exact arithmetic,
            # but not in float32: measured -4.55e-13 on an A100. Expression cannot be negative,
            # so the guarantee is made true here rather than left as an almost. The delta below
            # is computed after clamping and may of course be negative.
            np.maximum(predicted, 0.0, out=predicted)
            rows.append(predicted - control if self.output == "delta" else predicted)
            self.generations_.append(text.strip())
        return torch.from_numpy(np.stack(rows))

    def encode(self, input: Any) -> Tensor:
        """Predict for one control cell. Returns a (1, n_genes) tensor."""
        self._ensure_loaded()
        with torch.no_grad():
            return self._extract_embeddings(self._tokenize_batch([input]))

    def transform(self, x: Any) -> Tensor:
        """Map control cells (n_cells, n_genes) to predictions of the same shape."""
        if not self._genes:
            names = self._genes_from_datamodule()
            if names is None:
                raise ValueError(
                    "CellGemmaPredictor needs gene names: pass gene_names=, or a datamodule "
                    "whose dataset has feature_names."
                )
            self._set_genes(names)
        controls = x.detach().cpu().numpy() if isinstance(x, Tensor) else np.asarray(x)
        if controls.ndim != 2 or controls.shape[1] != len(self._genes):
            raise ValueError(
                f"Expected (n_cells, {len(self._genes)}) control expression, got {controls.shape}."
            )
        if self.validate_input:
            self._validate(controls)
        self.generations_ = []
        # The model samples, so the seed is what makes a run repeatable. It ADVANCES per call:
        # seeding with init_seed every time would make two calls on one control cell return the
        # same text, so averaging over repeated draws would average one draw with itself.
        torch.manual_seed(self.init_seed + self._n_transforms)
        self._n_transforms += 1
        return self.encode_batch(list(controls), batch_size=self.batch_size, show_progress=False)

    @property
    def modality(self) -> str:
        return "rna"

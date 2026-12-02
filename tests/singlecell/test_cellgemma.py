"""CellGemmaPredictor contracts on CPU, with a fake tokenizer and a fake language model."""

import json

import numpy as np
import pytest
import torch

from manylatents.algorithms.latent.foundation_encoder import FoundationEncoder
from manylatents.singlecell.algorithms.cellgemma import (
    PREAMBLE,
    CellGemmaPredictor,
    ExpressionDecoder,
    build_prompt,
    cell_sentence,
    parse_signed_genes,
    perturbation_text,
    residual_from_genes,
)

GENES = ["A", "B", "C", "D"]


class FakeTokenizer:
    eos_token_id, pad_token_id = 1, 0

    def __init__(self):
        self.prompts, self.kwargs = [], {}

    def __call__(self, prompts, **kwargs):
        self.prompts, self.kwargs = list(prompts), kwargs
        n = len(prompts)
        return {"input_ids": torch.ones(n, 3, dtype=torch.long), "attention_mask": torch.ones(n, 3, dtype=torch.long)}

    def convert_tokens_to_ids(self, token):
        return 2

    def batch_decode(self, ids, skip_special_tokens=True):
        return [self.reply for _ in ids]


class FakeModel:
    def __init__(self):
        self.calls = []

    def generate(self, input_ids, attention_mask, **kwargs):
        self.calls.append(kwargs)
        return torch.cat([input_ids, torch.full((len(input_ids), 2), 5)], dim=1)


def constant_decoder(value):
    return lambda features, baseline: torch.full((len(features), 1), value)


@pytest.fixture
def predictor():
    def make(reply="+C -A +NOT_A_GENE", **kwargs):
        kwargs.setdefault("targets", ["B"])
        p = CellGemmaPredictor(gene_names=GENES, device="cpu", **kwargs)
        p._tokenizer, p._model = FakeTokenizer(), FakeModel()
        p._tokenizer.reply = reply
        p._decoder = constant_decoder(0.5)
        p._mean_delta = {"A": 1.0, "B": -5.0}
        p._kg = {"B": "B\nB functional C\n"}
        return p

    return make


def test_cell_sentence_ranks_expressed_genes_only():
    assert cell_sentence(np.array([0.0, 3.0, 1.0, 2.0]), GENES) == "B D C"
    assert cell_sentence(np.array([0.0, 3.0, 1.0, 2.0]), GENES, k=2) == "B D"


def test_perturbation_text_uses_the_kg_sentence_or_the_bare_symbol():
    text = perturbation_text(["B", "Z"], "Gene activation", {"B": "B\nB functional C\n"})
    assert text == "Gene activation: B\nB functional C\nGene activation: Z"


def test_prompt_follows_the_model_card_layout():
    prompt = build_prompt("Gene knockdown: B", np.array([2.0, 1, 0, 0]), np.array([0.0, 1, 2, 0]), GENES)
    assert prompt == f"{PREAMBLE}\n\nGene knockdown: B\n\nSource: A B\n\nMean Global prediction: C B\nTarget: "


def test_parse_keeps_order_and_drops_unknown_tokens():
    idx = {g: i for i, g in enumerate(GENES)}
    assert parse_signed_genes("+c -A junk +ZZZ -D + -", idx) == ([2], [0, 3])


def test_decoder_never_goes_below_zero():
    torch.manual_seed(0)
    decoder = ExpressionDecoder(12, [8]).eval()
    baseline = torch.rand(64) * 3
    with torch.no_grad():
        residual = decoder(torch.randn(64, 12) * 5, baseline).ravel()
    assert torch.all(baseline + residual >= 0)


def test_residual_features_carry_direction_rank_and_list_sizes():
    seen = {}

    def decoder(features, baseline):
        seen["features"], seen["baseline"] = features, baseline
        return torch.arange(1.0, len(features) + 1).view(-1, 1)

    baseline = np.array([10.0, 20, 30, 40], dtype=np.float32)
    residual = residual_from_genes([2, 3], [0], baseline, decoder)
    assert seen["features"][:, :4].tolist() == [[1, 0, 2, 1], [1, 1, 2, 1], [0, 0, 2, 1]]
    assert seen["features"][:, 4:].tolist() == [[0] * 7 + [1]] * 3
    assert seen["baseline"].tolist() == [30, 40, 10]
    assert residual.tolist() == [3, 0, 1, 2]


def test_conforms_to_foundation_encoder(predictor):
    p = predictor()
    assert isinstance(p, FoundationEncoder)
    assert p.modality == "rna"
    assert p.embedding_dim == len(GENES)
    p.fit(torch.zeros(1, 4))


def test_transform_adds_the_residual_to_the_mean_shift_baseline(predictor):
    p = predictor()
    controls = torch.tensor([[1.0, 2.0, 0.0, 4.0], [0.0, 1.0, 3.0, 0.0]])
    out = p.transform(controls)
    # baseline = max(0, control + [1, -5, 0, 0]); the reply moves C and A by the decoder's 0.5
    expected = torch.tensor([[2.5, 0.0, 0.5, 4.0], [1.5, 0.0, 3.5, 0.0]])
    assert torch.allclose(out, expected)
    assert p.generations_ == ["+C -A +NOT_A_GENE"] * 2


def test_delta_output_subtracts_the_control(predictor):
    p = predictor(output="delta")
    out = p.transform(np.array([[1.0, 2.0, 0.0, 4.0]]))
    assert torch.allclose(out, torch.tensor([[1.5, -2.0, 0.5, 0.0]]))


def test_empty_reply_returns_the_mean_shift_baseline(predictor):
    out = predictor(reply="").transform(np.array([[1.0, 2.0, 0.0, 4.0]]))
    assert torch.allclose(out, torch.tensor([[2.0, 0.0, 0.0, 4.0]]))


def test_prompt_and_generation_settings_match_the_model_card(predictor):
    p = predictor(perturbation_label="Gene activation", batch_size=2)
    p.transform(np.array([[1.0, 2.0, 0.0, 4.0], [0.0, 1.0, 3.0, 0.0], [1.0, 1.0, 1.0, 1.0]]))
    prompt = p._tokenizer.prompts[0]
    assert prompt.startswith(f"<bos><|turn>user\n{PREAMBLE}\n\nGene activation: B\nB functional C\n\nSource: ")
    assert prompt.endswith("Target: <turn|>\n<|turn>model\n")
    assert p._tokenizer.kwargs["add_special_tokens"] is False
    assert len(p._model.calls) == 2  # 3 cells at batch_size 2
    call = p._model.calls[0]
    assert (call["do_sample"], call["temperature"], call["max_new_tokens"]) == (True, 0.7, 8192)
    assert call["eos_token_id"] == [1, 2]


def test_full_perturbation_text_is_used_as_given(predictor):
    p = predictor(targets=None, perturbation="Drug name: X\nConcentration: 0.5 uM")
    p.transform(np.array([[1.0, 2.0, 0.0, 4.0]]))
    assert "\n\nDrug name: X\nConcentration: 0.5 uM\n\nSource: " in p._tokenizer.prompts[0]


def test_constructor_rejects_ambiguous_arguments():
    with pytest.raises(ValueError, match="exactly one"):
        CellGemmaPredictor()
    with pytest.raises(ValueError, match="exactly one"):
        CellGemmaPredictor(targets=["A"], perturbation="x")
    with pytest.raises(ValueError, match="output"):
        CellGemmaPredictor(targets=["A"], output="embedding")
    with pytest.raises(TypeError):
        CellGemmaPredictor(targets=["A"], decodr="k562")


def test_transform_checks_gene_names_and_shape(predictor):
    with pytest.raises(ValueError, match="gene names"):
        CellGemmaPredictor(targets=["A"]).transform(np.zeros((1, 4)))
    with pytest.raises(ValueError, match="Expected"):
        predictor().transform(np.zeros((1, 3)))


def test_gene_names_come_from_the_datamodule():
    class Dataset:
        feature_names = ["a", "b"]

    class DataModule:
        train_dataset = Dataset()

    p = CellGemmaPredictor(targets=["A"], datamodule=DataModule(), device="cpu")
    p._tokenizer, p._model = FakeTokenizer(), FakeModel()
    p._tokenizer.reply = "+B"
    p._decoder = constant_decoder(1.0)
    assert torch.allclose(p.transform(np.array([[1.0, 0.0]])), torch.tensor([[1.0, 1.0]]))


def test_decoder_files_load_from_a_local_copy(tmp_path, monkeypatch):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    folder = tmp_path / "decoders" / "toy"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [4]}))
    (folder / "mean_delta_global.json").write_text(json.dumps({"a": 0.25}))
    # bn0 is also mlp[0], so the state dict names each of its tensors twice, as the released file does.
    state = {name: tensor.clone() for name, tensor in ExpressionDecoder(12, [4]).state_dict().items()}
    safetensors_torch.save_file(state, str(folder / "model.safetensors"))
    (tmp_path / "kg_sentences.json").write_text(json.dumps({"A": "A\nA functional B"}))

    class Loaded:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda source: FakeTokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda source, dtype: Loaded())

    p = CellGemmaPredictor(targets=["A"], decoder="toy", gene_names=GENES, weights_path=str(tmp_path), device="cpu")
    p._ensure_loaded()
    assert p._mean_delta == {"A": 0.25}
    assert p._kg["A"].startswith("A\n")
    assert isinstance(p._decoder, ExpressionDecoder) and not p._decoder.training

    missing = CellGemmaPredictor(targets=["A"], decoder="absent", gene_names=GENES, weights_path=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="absent"):
        missing._ensure_loaded()

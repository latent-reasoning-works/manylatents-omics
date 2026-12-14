"""Offline checks for the scShapeBench loaders and download script."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

pytest.importorskip("pyarrow")

import manylatents.omics_plugin  # Register the data-path resolver.
from manylatents.singlecell.data import scshapebench as sb
from scripts import download_scshapebench as dl

CLASSES = ["archetypal", "multi_branch", "simple_traj", "clusters"]


def _annotations(root: Path) -> None:
    # SCD-0001: 6 of 9 say multi_branch, 5 say clusters -> both active.
    # SCD-0002: no class reaches 5 votes -> dropped from high_support.
    rows = []
    for i in range(9):
        rows.append(("SCD-0001", i, 0, int(i < 6), 0, int(i >= 4)))
        rows.append(("SCD-0002", i, int(i < 4), 0, int(i >= 5), 0))
    frame = pd.DataFrame(rows, columns=["dataset_id", "annotator_id", *CLASSES])
    (root / "labels").mkdir(parents=True)
    frame.to_parquet(root / "labels" / "annotations.parquet")
    aggregated = pd.DataFrame(
        [("SCD-0001", "majority", 0.0, 1.0, 0.0, 1.0)],
        columns=["dataset_id", "aggregation", *CLASSES],
    )
    aggregated.to_parquet(root / "labels" / "labels.parquet")


def _synthetic(root: Path, sample_id: int) -> None:
    out = root / "data" / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"sample_{sample_id:05d}"
    np.savez(
        f"{stem}.npz",
        nodes=np.arange(3),
        edges=np.array([[0, 1], [1, 2]]),
        positions=np.zeros((3, 2)),
        clean_points=np.ones((5, 2)),
        noisy_points=np.full((5, 2), 2.0),
    )
    Path(f"{stem}.json").write_text(json.dumps({"sample_id": sample_id, "num_components": 1}))


def test_high_support_matches_the_benchmark_rule(tmp_path):
    _annotations(tmp_path)

    labels = sb.load_shape_labels("high_support", root=tmp_path)

    assert labels == {
        "SCD-0001": {"archetypal": 0, "multi_branch": 1, "simple_traj": 0, "clusters": 1}
    }


def test_published_aggregation_is_read_as_is(tmp_path):
    _annotations(tmp_path)

    labels = sb.load_shape_labels("majority", root=tmp_path)

    assert labels["SCD-0001"]["multi_branch"] == 1.0
    with pytest.raises(ValueError, match="unknown aggregation"):
        sb.load_shape_labels("nonsense", root=tmp_path)


def test_load_synthetic_returns_points_graph_and_metadata(tmp_path):
    _synthetic(tmp_path, 7)

    sample = sb.load_synthetic(7, root=tmp_path)

    assert sample["points"].shape == (5, 2)
    assert (sample["points"] == 2.0).all()  # noisy points, not clean
    assert sample["graph"]["edges"] == [[0, 1], [1, 2]]
    assert sorted(sample["graph"]["node_positions"]) == ["0", "1", "2"]
    assert sample["meta"]["num_components"] == 1
    assert sb.list_synthetic(root=tmp_path) == [7]


def test_root_follows_manylatents_data(tmp_path, monkeypatch):
    monkeypatch.setenv("MANYLATENTS_DATA", str(tmp_path))

    assert sb.scshapebench_root() == tmp_path / "scshapebench"


def test_config_points_at_a_sample_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("MANYLATENTS_DATA", str(tmp_path))
    config = OmegaConf.load(
        Path(__file__).resolve().parents[2]
        / "manylatents/singlecell/configs/data/scshapebench.yaml"
    )

    sample = tmp_path / "scshapebench" / "data" / "sample"
    sample.mkdir(parents=True)
    (sample / "SCD-0010.h5ad").touch()

    assert Path(config.adata_path) == sample / "SCD-0010.h5ad"
    assert sb.real_path("SCD-0010") == sample / "SCD-0010.h5ad"
    assert sb.list_real() == ["SCD-0010"]
    assert config.label_key == "leiden"


def test_download_subsets_are_patterns(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(dl, "snapshot_download", lambda **kw: calls.update(kw) or kw["local_dir"])

    dl.download("local", tmp_path)

    assert calls["repo_id"] == "scShape-Benchmark/scShapeBench"
    assert calls["repo_type"] == "dataset"
    assert "data/scRNAseq/*" not in calls["allow_patterns"]
    assert "labels/*" in calls["allow_patterns"]
    with pytest.raises(ValueError, match="unknown subset"):
        dl.download("everything", tmp_path)


def test_listing_a_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no synthetic samples"):
        sb.list_synthetic(root=tmp_path)
    with pytest.raises(FileNotFoundError, match="no real datasets"):
        sb.list_real(root=tmp_path)


def test_partial_real_download(tmp_path):
    data = tmp_path / 'data'
    sample = data / 'sample'
    full = data / 'scRNAseq'
    sample.mkdir(parents=True)
    full.mkdir()
    assert sb.list_real(tmp_path) == []
    (sample / 'SCD-0010.h5ad').touch()
    (full / 'SCD-0010.h5ad').mkdir()  # A directory is not a dataset.
    assert sb.real_path('SCD-0010', tmp_path) == sample / 'SCD-0010.h5ad'
    (full / 'SCD-0010.h5ad').rmdir()
    (full / 'SCD-0010.h5ad').touch()
    assert sb.real_path('SCD-0010', tmp_path) == full / 'SCD-0010.h5ad'
    assert sb.list_real(tmp_path) == ['SCD-0010']
    with pytest.raises(FileNotFoundError, match='SCD-9999.h5ad'):
        sb.real_path('SCD-9999', tmp_path)


@pytest.mark.parametrize('missing', ['.npz', '.json'])
def test_partial_synthetic_download(tmp_path, missing):
    _synthetic(tmp_path, 7)
    folder = tmp_path / 'data/synthetic'
    (folder / f'sample_00007{missing}').unlink()
    assert sb.list_synthetic(tmp_path) == []
    with pytest.raises(FileNotFoundError, match='missing synthetic sample file'):
        sb.load_synthetic(7, tmp_path)


def test_synthetic_listing_ignores_noncanonical_files(tmp_path):
    _synthetic(tmp_path, 10)
    _synthetic(tmp_path, 2)
    folder = tmp_path / 'data/synthetic'
    for stem in ['sample_notes', 'sample_3', 'sample_000002']:
        (folder / f'{stem}.npz').touch()
        (folder / f'{stem}.json').touch()
    (folder / 'sample_00004.npz').mkdir()
    (folder / 'sample_00004.json').touch()
    assert sb.list_synthetic(tmp_path) == [2, 10]


@pytest.mark.parametrize('annotators', [0, 4, 5, 9])
def test_high_support_is_an_absolute_count(tmp_path, annotators):
    folder = tmp_path / 'labels'
    folder.mkdir()
    pd.DataFrame(
        [('SCD-0001', i, 1, 0, 0, 0) for i in range(annotators)],
        columns=['dataset_id', 'annotator_id', *CLASSES],
    ).to_parquet(folder / 'annotations.parquet')
    labels = sb.load_shape_labels(root=tmp_path)
    assert labels == ({'SCD-0001': dict(zip(CLASSES, [1, 0, 0, 0]))} if annotators >= 5 else {})


@pytest.mark.parametrize('aggregation', sb.PUBLISHED_AGGREGATIONS)
def test_all_published_aggregations_preserve_values(tmp_path, aggregation):
    folder = tmp_path / 'labels'
    folder.mkdir()
    values = [0.125, 0.5, 0.75, 1.0]
    pd.DataFrame(
        [('SCD-0001', aggregation, *values), ('SCD-0002', 'ignored', *values)],
        columns=['dataset_id', 'aggregation', *CLASSES],
    ).to_parquet(folder / 'labels.parquet')
    assert sb.load_shape_labels(aggregation, tmp_path) == {'SCD-0001': dict(zip(CLASSES, values))}


def test_config_is_discovered_and_loads_offline(tmp_path, monkeypatch):
    import anndata as ad
    from hydra import compose, initialize_config_module
    from hydra.utils import instantiate

    monkeypatch.setenv('MANYLATENTS_DATA', str(tmp_path))
    path = tmp_path / 'scshapebench/data/sample/SCD-0010.h5ad'
    path.parent.mkdir(parents=True)
    ad.AnnData(
        X=np.ones((3, 2), dtype=np.float32),
        obs=pd.DataFrame({'leiden': ['0', '1', '0']}, index=['a', 'b', 'c']),
    ).write_h5ad(path)
    with initialize_config_module(config_module='manylatents.configs', version_base=None):
        config = compose(config_name='config', overrides=['data=scshapebench'])
    dm = instantiate(config.data)
    dm.setup()
    assert len(dm.train_dataset) == 3
    assert dm.train_dataset is dm.test_dataset


def test_import_does_not_download(monkeypatch):
    import importlib
    import huggingface_hub

    def forbidden(*args, **kwargs):
        pytest.fail('import triggered a download')

    with monkeypatch.context() as patch:
        patch.setattr(huggingface_hub, 'snapshot_download', forbidden)
        importlib.reload(dl)
        importlib.reload(sb)
    importlib.reload(dl)


def test_download_all_and_cli_default(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(dl, 'snapshot_download', lambda **kw: calls.append(kw) or kw['local_dir'])
    dl.download('all', tmp_path)
    assert calls[-1]['allow_patterns'] is None
    monkeypatch.setenv('MANYLATENTS_DATA', str(tmp_path))
    monkeypatch.setattr('sys.argv', ['download_scshapebench'])
    dl.main()
    assert calls[-1]['local_dir'] == str(tmp_path / 'scshapebench')
    assert calls[-1]['allow_patterns'] == dl.SUBSETS['local']

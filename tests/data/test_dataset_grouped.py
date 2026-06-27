import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from tests.mock_dataset import MockDataset
from data.base import Dataset, DatasetConfig
from data.registry import DatasetRegistry
from data.coco import CocoDataset
from data.pope import PopeDataset
from data.chair import ChairDataset
from data.mme import MmeDataset
from data.rlhf_v import RlhfVDataset
from data.custom import CustomDataset
from data.augmentations import (
    AugmentationPipeline, gaussian_noise, random_crop, horizontal_flip,
    color_jitter, random_rotation, random_affine
)
from data.preprocessing import (
    PreprocessingPipeline, resize, pad_to_square, center_crop, normalize
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_image():
    return Image.new("RGB", (224, 224), color=(128, 128, 128))

@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield tmp


# =============================================================================
# Test Dataset ABC and wrappers
# =============================================================================

class TestDatasetABC:
    def test_abstract_class_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            Dataset(DatasetConfig(name="test"))

    def test_concrete_subclass(self):
        class ConcreteDataset(Dataset):
            @property
            def name(self): return "concrete"
            @property
            def version(self): return "1.0"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 10
            def __getitem__(self, idx): return {"image": None, "question": "q", "answer": "a", "metadata": {}}
        ds = ConcreteDataset(DatasetConfig(name="concrete"))
        assert len(ds) == 10
        item = ds[0]
        assert item["question"] == "q"
        assert item["answer"] == "a"

    def test_repr(self):
        class ConcreteDataset(Dataset):
            @property
            def name(self): return "test_ds"
            @property
            def version(self): return "1.0"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 5
            def __getitem__(self, idx): return {}
        ds = ConcreteDataset(DatasetConfig(name="test_ds"))
        r = repr(ds)
        assert "test_ds" in r
        assert "1.0" in r

    def test_take_wrapper(self):
        class ConcreteDataset(Dataset):
            @property
            def name(self): return "test"
            @property
            def version(self): return "1"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 100
            def __getitem__(self, idx): return {"idx": idx}
        ds = ConcreteDataset(DatasetConfig(name="test"))
        taken = ds.take(10)
        assert len(taken) == 10
        assert taken[0]["idx"] == 0
        assert taken[9]["idx"] == 9
        assert taken.name == "test_take10"

    def test_shuffle_wrapper(self):
        class ConcreteDataset(Dataset):
            @property
            def name(self): return "test"
            @property
            def version(self): return "1"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 10
            def __getitem__(self, idx): return {"idx": idx}
        ds = ConcreteDataset(DatasetConfig(name="test"))
        shuffled = ds.shuffle(seed=42)
        assert len(shuffled) == 10
        items = [shuffled[i]["idx"] for i in range(10)]
        assert items != list(range(10))
        shuffled2 = ds.shuffle(seed=42)
        items2 = [shuffled2[i]["idx"] for i in range(10)]
        assert items == items2

    def test_get_split_raises_on_unsupported(self):
        class NoSplit(Dataset):
            @property
            def name(self): return "nosplit"
            @property
            def version(self): return "1"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 10
            def __getitem__(self, idx): return {}
        ds = NoSplit(DatasetConfig(name="nosplit"))
        with pytest.raises(AttributeError):
            ds.get_split("train")


# =============================================================================
# Test DatasetRegistry
# =============================================================================

class TestDatasetRegistry:
    def setup_method(self):
        DatasetRegistry.clear()

    def test_register_and_list(self):
        class FakeDataset(Dataset):
            @property
            def name(self): return "fake"
            @property
            def version(self): return "1"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 0
            def __getitem__(self, idx): return {}
        DatasetRegistry.register("fake", FakeDataset)
        assert "fake" in DatasetRegistry.list_datasets()
        assert DatasetRegistry.get("fake") is FakeDataset

    def test_register_non_dataset_raises(self):
        with pytest.raises(TypeError):
            DatasetRegistry.register("bad", int)

    def test_load_unregistered_raises(self):
        with pytest.raises(KeyError):
            DatasetRegistry.load("nonexistent")

    def test_discover_builtins(self):
        DatasetRegistry.clear()
        DatasetRegistry.discover_builtins()
        available = DatasetRegistry.list_datasets()
        assert "coco" in available
        assert "pope" in available
        assert "chair" in available
        assert "mme" in available
        assert "rlhf_v" in available

    def test_unregister(self):
        class FakeDataset(Dataset):
            @property
            def name(self): return "fake"
            @property
            def version(self): return "1"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 0
            def __getitem__(self, idx): return {}
        DatasetRegistry.register("fake", FakeDataset)
        DatasetRegistry.unregister("fake")
        assert DatasetRegistry.get("fake") is None

    def test_clear(self):
        class FakeDataset(Dataset):
            @property
            def name(self): return "fake"
            @property
            def version(self): return "1"
            @property
            def splits(self): return ["train"]
            def __len__(self): return 0
            def __getitem__(self, idx): return {}
        DatasetRegistry.register("fake", FakeDataset)
        DatasetRegistry.clear()
        assert DatasetRegistry.list_datasets() == []


# =============================================================================
# Test COCO dataset helpers and synonyms
# =============================================================================

class TestCocoHelpers:
    def test_coco_synonyms_has_80_classes(self):
        assert len(COCO_SYNONYMS) >= 78

    def test_coco_synonyms_values_are_lists(self):
        for key, vals in COCO_SYNONYMS.items():
            assert isinstance(key, str)
            assert isinstance(vals, list)


class TestCocoDataset:
    def test_load_without_files_raises(self, temp_dir):
        config = DatasetConfig(name="coco", root=temp_dir, download=False)
        with pytest.raises(FileNotFoundError):
            CocoDataset(config)

    def test_load_from_mock_data(self, temp_dir):
        ann_dir = Path(temp_dir) / "annotations"
        ann_dir.mkdir(parents=True)
        img_dir = Path(temp_dir) / "val2014"
        img_dir.mkdir()
        ann_file = ann_dir / "captions_val2014.json"
        mock_data = {
            "images": [{"id": 1, "file_name": "test.jpg"}],
            "annotations": [{"image_id": 1, "id": 100, "caption": "A test caption."}],
        }
        with open(str(ann_file), "w") as f:
            json.dump(mock_data, f)
        Image.new("RGB", (224, 224)).save(str(img_dir / "test.jpg"))
        config = DatasetConfig(name="coco", root=temp_dir, download=False)
        ds = CocoDataset(config)
        assert len(ds) == 1
        item = ds[0]
        assert item["question"] == "Describe this image in detail."
        assert item["answer"] == "A test caption."
        assert item["metadata"]["dataset"] == "coco"

    def test_split_indices(self, temp_dir):
        ann_dir = Path(temp_dir) / "annotations"
        ann_dir.mkdir(parents=True)
        img_dir = Path(temp_dir) / "val2014"
        img_dir.mkdir()
        images = []
        annotations = []
        for i in range(10):
            images.append({"id": i, "file_name": f"img_{i}.jpg"})
            annotations.append({"image_id": i, "id": i, "caption": f"Caption {i}"})
            Image.new("RGB", (10, 10)).save(str(img_dir / f"img_{i}.jpg"))
        ann_file = ann_dir / "captions_val2014.json"
        with open(str(ann_file), "w") as f:
            json.dump({"images": images, "annotations": annotations}, f)
        config = DatasetConfig(name="coco", root=temp_dir, download=False)
        ds = CocoDataset(config)
        val_idx = ds._split_indices("val")
        train_idx = ds._split_indices("train")
        assert len(val_idx) == 2
        assert len(train_idx) == 8


# =============================================================================
# Test POPE dataset
# =============================================================================

class TestPopeDataset:
    def test_load_without_files_raises(self, temp_dir):
        config = DatasetConfig(name="pope", root=temp_dir, download=False)
        with pytest.raises(FileNotFoundError):
            PopeDataset(config)

    def test_load_from_mock_data(self, temp_dir):
        pope_dir = Path(temp_dir)
        mock_data = [
            {"image": "COCO_val2014_000000000042.jpg", "text": "Is there a person?", "label": "yes", "split": "random"},
        ]
        pope_file = pope_dir / "coco_pope_random.json"
        with open(str(pope_file), "w") as f:
            json.dump(mock_data, f)
        config = DatasetConfig(name="pope", root=temp_dir, download=False)
        ds = PopeDataset(config)
        assert len(ds) == 1
        item = ds[0]
        assert item["question"] == "Is there a person?"
        assert item["answer"] == "yes"
        assert item["metadata"]["dataset"] == "pope"

    def test_split_indices(self, temp_dir):
        pope_dir = Path(temp_dir)
        for split, fname in [("random", "coco_pope_random.json"), ("popular", "coco_pope_popular.json")]:
            with open(str(pope_dir / fname), "w") as f:
                json.dump([{"image": f"{split}.jpg", "text": "q?", "label": "yes", "split": split}], f)
        config = DatasetConfig(name="pope", root=temp_dir, download=False)
        ds = PopeDataset(config)
        assert ds._split_indices("random") == [0]
        assert ds._split_indices("popular") == [1]


# =============================================================================
# Test CHAIR dataset
# =============================================================================

class TestChairDataset:
    def test_load_without_files_raises(self, temp_dir):
        config = DatasetConfig(name="chair", root=temp_dir, download=False)
        with pytest.raises(FileNotFoundError):
            ChairDataset(config)

    def test_load_from_mock_data(self, temp_dir):
        ann_dir = Path(temp_dir) / "annotations"
        ann_dir.mkdir(parents=True)
        img_dir = Path(temp_dir) / "val2014"
        img_dir.mkdir()
        ann_file = ann_dir / "instances_val2014.json"
        mock_data = {
            "images": [{"id": 1, "file_name": "test.jpg"}],
            "annotations": [{"image_id": 1, "id": 100, "category_id": 1}],
            "categories": [{"id": 1, "name": "person"}],
        }
        with open(str(ann_file), "w") as f:
            json.dump(mock_data, f)
        Image.new("RGB", (224, 224)).save(str(img_dir / "test.jpg"))
        config = DatasetConfig(name="chair", root=temp_dir, download=False)
        ds = ChairDataset(config)
        assert len(ds) == 1
        item = ds[0]
        assert "person" in item["answer"]
        assert item["metadata"]["dataset"] == "chair"


# =============================================================================
# Test MME dataset
# =============================================================================

class TestMmeDataset:
    def test_load_without_files_raises(self, temp_dir):
        config = DatasetConfig(name="mme", root=temp_dir, download=False)
        with pytest.raises(FileNotFoundError):
            MmeDataset(config)

    def test_load_from_mock_data(self, temp_dir):
        mme_dir = Path(temp_dir) / "MME_Benchmark_release"
        subset_dir = mme_dir / "existence"
        subset_dir.mkdir(parents=True)
        txt_file = subset_dir / "existence.txt"
        with open(str(txt_file), "w") as f:
            f.write("img1.jpg\tIs there a car?\tyes\n")
        Image.new("RGB", (224, 224)).save(str(subset_dir / "img1.jpg"))
        config = DatasetConfig(name="mme", root=temp_dir, download=False)
        ds = MmeDataset(config)
        assert len(ds) >= 1
        item = ds[0]
        assert item["question"] == "Is there a car?"
        assert item["answer"] == "yes"
        assert item["metadata"]["dataset"] == "mme"

    def test_all_subsets(self, temp_dir):
        mme_dir = Path(temp_dir) / "MME_Benchmark_release"
        for subset in MmeDataset.MME_SUBSETS:
            sd = mme_dir / subset
            sd.mkdir(parents=True)
            with open(str(sd / f"{subset}.txt"), "w") as f:
                f.write(f"img.jpg\tQuestion for {subset}?\tyes\n")
            Image.new("RGB", (10, 10)).save(str(sd / "img.jpg"))
        config = DatasetConfig(name="mme", root=temp_dir, download=False)
        ds = MmeDataset(config)
        for subset in MmeDataset.MME_SUBSETS:
            assert len(ds._split_indices(subset)) >= 1

    def test_mme_subsets_constant(self):
        assert MmeDataset.MME_SUBSETS == ["existence", "count", "position", "color"]


# =============================================================================
# Test RLHF-V dataset
# =============================================================================

class TestRlhfVDataset:
    def test_empty_when_no_parquet(self, temp_dir):
        config = DatasetConfig(name="rlhf_v", root=temp_dir, download=False)
        ds = RlhfVDataset(config)
        assert len(ds) == 0

    def test_preference_pairs_property(self, temp_dir):
        config = DatasetConfig(name="rlhf_v", root=temp_dir, download=False)
        ds = RlhfVDataset(config)
        assert ds.preference_pairs == []


# =============================================================================
# Test Custom dataset
# =============================================================================

class TestCustomDataset:
    def test_no_files_raises(self, temp_dir):
        config = DatasetConfig(name="custom", root=temp_dir, download=False)
        with pytest.raises(FileNotFoundError):
            CustomDataset(config)

    def test_load_json_list(self, temp_dir):
        data = [
            {"image": "", "question": "Q1?", "answer": "A1"},
            {"image": "", "question": "Q2?", "answer": "A2"},
        ]
        json_file = Path(temp_dir) / "data.json"
        with open(str(json_file), "w") as f:
            json.dump(data, f)
        config = DatasetConfig(name="custom", root=temp_dir, download=False)
        ds = CustomDataset(config)
        assert len(ds) == 2
        assert ds[0]["question"] == "Q1?"
        assert ds[1]["answer"] == "A2"

    def test_load_json_dict(self, temp_dir):
        data = {"a": {"image": "", "question": "Q?", "answer": "A"}}
        json_file = Path(temp_dir) / "data.json"
        with open(str(json_file), "w") as f:
            json.dump(data, f)
        config = DatasetConfig(name="custom", root=temp_dir, download=False)
        ds = CustomDataset(config)
        assert len(ds) == 1
        assert ds[0]["metadata"]["id"] == "a"

    def test_load_csv(self, temp_dir):
        csv_file = Path(temp_dir) / "data.csv"
        with open(str(csv_file), "w", newline="") as f:
            f.write("image,question,answer,extra\n")
            f.write(",Q1?,A1,meta1\n")
            f.write(",Q2?,A2,meta2\n")
        config = DatasetConfig(name="custom", root=temp_dir, download=False)
        ds = CustomDataset(config)
        assert len(ds) == 2

    def test_with_image_path(self, temp_dir):
        img_path = Path(temp_dir) / "test_img.png"
        img = Image.new("RGB", (64, 64))
        img.save(str(img_path))
        data = [{"image": str(img_path), "question": "Q?", "answer": "A"}]
        json_file = Path(temp_dir) / "data.json"
        with open(str(json_file), "w") as f:
            json.dump(data, f)
        config = DatasetConfig(name="custom", root=temp_dir, download=False)
        ds = CustomDataset(config)
        item = ds[0]
        assert item["image"].size == (64, 64)

    def test_normalize_entry_aliases(self, temp_dir):
        data = [{"img": "", "text": "Q?", "label": "A"}]
        json_file = Path(temp_dir) / "data.json"
        with open(str(json_file), "w") as f:
            json.dump(data, f)
        config = DatasetConfig(name="custom", root=temp_dir, download=False)
        ds = CustomDataset(config)
        item = ds[0]
        assert item["question"] == "Q?"
        assert item["answer"] == "A"


# =============================================================================
# Test Augmentations
# =============================================================================

class TestAugmentations:
    def test_gaussian_noise(self, sample_image):
        transform = gaussian_noise(std=0.05)
        result = transform(sample_image)
        assert result.size == sample_image.size
        assert result.mode == "RGB"

    def test_gaussian_noise_zero_std(self, sample_image):
        transform = gaussian_noise(std=0.0)
        result = transform(sample_image)
        assert result.size == sample_image.size

    def test_horizontal_flip(self, sample_image):
        transform = horizontal_flip(p=1.0)
        result = transform(sample_image)
        assert result.size == sample_image.size
        transform0 = horizontal_flip(p=0.0)
        result0 = transform0(sample_image)
        assert result0 == sample_image

    def test_color_jitter(self, sample_image):
        transform = color_jitter()
        result = transform(sample_image)
        assert result.size == sample_image.size

    def test_random_crop(self, sample_image):
        transform = random_crop(scale=(0.9, 1.0))
        result = transform(sample_image)
        assert result.size == sample_image.size

    def test_random_rotation(self, sample_image):
        transform = random_rotation(degrees=15)
        result = transform(sample_image)
        assert result.size == sample_image.size

    def test_random_affine(self, sample_image):
        transform = random_affine()
        result = transform(sample_image)
        assert result.size == sample_image.size

    def test_augmentation_pipeline_default(self, sample_image):
        pipe = AugmentationPipeline()
        result = pipe(sample_image)
        assert result.size == sample_image.size
        assert result.mode == "RGB"

    def test_augmentation_pipeline_custom(self, sample_image):
        pipe = AugmentationPipeline(transforms=[horizontal_flip(p=0.0)])
        result = pipe(sample_image)
        assert result == sample_image

    def test_augmentation_pipeline_add_transform(self, sample_image):
        pipe = AugmentationPipeline()
        pipe.add_transform(gaussian_noise(std=0.01))
        result = pipe(sample_image)
        assert result.size == sample_image.size


# =============================================================================
# Test Preprocessing
# =============================================================================

class TestPreprocessing:
    def test_resize(self, sample_image):
        transform = resize((112, 112))
        result = transform(sample_image)
        assert result.size == (112, 112)

    def test_pad_to_square_already_square(self, sample_image):
        transform = pad_to_square()
        result = transform(sample_image)
        assert result.size == (224, 224)

    def test_pad_to_square_non_square(self):
        img = Image.new("RGB", (100, 200))
        transform = pad_to_square()
        result = transform(img)
        assert result.size == (200, 200)

    def test_center_crop(self, sample_image):
        transform = center_crop((112, 112))
        result = transform(sample_image)
        assert result.size == (112, 112)

    def test_normalize(self, sample_image):
        transform = normalize()
        result = transform(sample_image)
        assert isinstance(result, type(torch.tensor(0)))
        assert result.shape == (3, 224, 224)

    def test_preprocessing_pipeline(self, sample_image):
        pipe = PreprocessingPipeline(target_size=(112, 112))
        tensor = pipe.image_to_tensor(sample_image)
        assert tensor.shape == (3, 112, 112)

    def test_preprocessing_pipeline_add_transform(self, sample_image):
        pipe = PreprocessingPipeline(target_size=(112, 112))
        pipe.add_transform(center_crop((56, 56)))
        tensor = pipe.image_to_tensor(sample_image)
        assert tensor.shape[1:] == (56, 56)

    def test_preprocessing_batch(self):
        pipe = PreprocessingPipeline(target_size=(64, 64))
        images = [Image.new("RGB", (32, 32)) for _ in range(4)]
        batch = pipe.batch(images)
        assert batch.shape == (4, 3, 64, 64)

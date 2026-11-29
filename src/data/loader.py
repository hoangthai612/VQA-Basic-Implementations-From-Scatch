"""Raw VQA annotation parsing and class-label mapping utilities."""

from pathlib import Path
from typing import Dict, List, Tuple, Union

from src.config import DATA_DIR


def load_data(set_path: Union[str, Path]) -> List[Dict[str, str]]:
    
    """Parse a VQA 2.0 yes/no annotation file.

    Each line has the format:
        IMAGE_NAME#N<TAB>QUESTION ? ANSWER

    Returns:
        List of dicts with keys 'image_path'``, ``'question'``, and ``'answer'``.
    """
    data: List[Dict[str, str]] = []
    
    data = []
    
    with open(set_path, "r") as f:
        
        lines = f.readlines()
        
        for line in lines:
            
            temp = line.split('\t')
            qa = temp[1].split('?')
            
            if len(qa) == 3:
                answer = qa[2].strip()
            
            else:
                answer = qa[1].strip()
                
            data_sample = {
                'image_path': temp[0][:-2],
                'question': qa[0] + '?',
                'answer': answer 
            }
            
            data.append(data_sample)
        
        return data


def load_splits(
    data_dir: Union[str, Path] = DATA_DIR,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    
    """Load train, validation (dev), and test splits from ``data_dir``."""
    
    data_dir = Path(data_dir)
    
    train_data = load_data(data_dir / "vaq2.0.TrainImages.txt")
    val_data = load_data(data_dir / "vaq2.0.DevImages.txt")
    test_data = load_data(data_dir / "vaq2.0.TestImages.txt")
    
    return train_data, val_data, test_data


def build_label_mappings(
    train_data: List[Dict[str, str]],
) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    
    """Build deterministic class list, label-to-index, and index-to-label mappings.

    Using ``sorted()`` keeps the class order fixed across runs.
    """
    
    classes = sorted(set([sample['answer'] for sample in train_data]))
    
    label2idx = {
        cls_name : idx for idx, cls_name in enumerate(classes)
    }
    
    idx2label = {
        idx : cls_name for idx, cls_name in enumerate(classes)
    }
    return classes, label2idx, idx2label

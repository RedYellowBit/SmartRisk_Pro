import pickle
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
import json

@dataclass
class ModelMetadata:
    version: str
    created_at: datetime
    training_samples: int
    features: list
    performance_metrics: Dict[str, float]
    model_hash: str
    
    def to_dict(self) -> dict:
        data = asdict(self)
        data['created_at'] = self.created_at.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: dict) -> 'ModelMetadata':
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        return cls(**data)

class ModelRegistry:
    def __init__(self, registry_path: str = "./model_registry"):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(exist_ok=True)
        self.metadata_file = self.registry_path / "metadata.json"
        self._load_metadata()
    
    def _load_metadata(self):
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.metadata_store = json.load(f)
        else:
            self.metadata_store = {}
    
    def _save_metadata(self):
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata_store, f, indent=2)
    
    def save_model(self, model: Any, scaler: Any, metadata: ModelMetadata) -> str:
        model_data = {
            'model': model,
            'scaler': scaler,
            'metadata': metadata
        }
        
        model_bytes = pickle.dumps(model_data)
        model_hash = hashlib.sha256(model_bytes).hexdigest()[:16]
        
        model_path = self.registry_path / f"model_{metadata.version}_{model_hash}.pkl"
        with open(model_path, 'wb') as f:
            f.write(model_bytes)
        
        self.metadata_store[metadata.version] = {
            'metadata': metadata.to_dict(),
            'path': str(model_path),
            'hash': model_hash
        }
        self._save_metadata()
        
        return metadata.version
    
    def load_model(self, version: str) -> Optional[tuple]:
        if version not in self.metadata_store:
            return None
        
        model_info = self.metadata_store[version]
        model_path = Path(model_info['path'])
        
        if not model_path.exists():
            return None
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        return model_data['model'], model_data['scaler'], model_data['metadata']
    
    def get_latest_version(self) -> Optional[str]:
        if not self.metadata_store:
            return None
        
        versions = sorted(
            self.metadata_store.items(),
            key=lambda x: datetime.fromisoformat(x[1]['metadata']['created_at']),
            reverse=True
        )
        return versions[0][0] if versions else None
    
    def list_versions(self) -> list:
        return list(self.metadata_store.keys())

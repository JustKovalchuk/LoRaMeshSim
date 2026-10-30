from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
from typing import Any, Optional, Union
import numpy as np


@dataclass
class NetworkSnapshot:
    time: float
    event: str
    details: dict[str, Any] = field(default_factory=dict)
    positions: Union[np.ndarray, list[list[float]]] = field(default_factory=list)
    parent: Union[np.ndarray, list[int]] = field(default_factory=list)
    direct_links: Union[np.ndarray, list[bool]] = field(default_factory=list)
    obstacles: list[dict[str, float]] = field(default_factory=list)
    success_packets: int = 0
    total_packets: int = 0

    @property
    def pdr(self) -> float:
        if self.total_packets == 0:
            return 0.0
        return (self.success_packets / self.total_packets) * 100.0

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        pos = self.positions.tolist() if isinstance(self.positions, np.ndarray) else self.positions
        p = self.parent.tolist() if isinstance(self.parent, np.ndarray) else list(self.parent)
        dl = self.direct_links.tolist() if isinstance(self.direct_links, np.ndarray) else list(self.direct_links)
        return {
            "time": round(float(self.time), 3),
            "event": self.event,
            "details": self.details,
            "positions": pos,
            "parent": p,
            "direct_links": dl,
            "obstacles": self.obstacles,
            "success_packets": int(self.success_packets),
            "total_packets": int(self.total_packets),
            "pdr": round(self.pdr, 2),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def create(
        cls,
        time: float,
        event: str,
        positions: np.ndarray,
        parent: np.ndarray,
        direct_links: np.ndarray,
        details: Optional[dict[str, Any]] = None,
        obstacles: Optional[list[Any]] = None,
        success_packets: int = 0,
        total_packets: int = 0,
        copy_arrays: bool = False,
    ) -> "NetworkSnapshot":
        obs_list = []
        if obstacles:
            if obstacles and isinstance(obstacles[0], dict):
                obs_list = obstacles
            else:
                for obs in obstacles:
                    if hasattr(obs, "to_dict"):
                        obs_list.append(obs.to_dict())
                    elif isinstance(obs, (tuple, list)) and len(obs) == 4:
                        obs_list.append({"x": obs[0], "y": obs[1], "w": obs[2], "h": obs[3]})
                    elif isinstance(obs, dict):
                        obs_list.append(obs)

        return cls(
            time=float(time),
            event=str(event),
            details=details or {},
            positions=positions.copy() if (copy_arrays and isinstance(positions, np.ndarray)) else positions,
            parent=parent.copy() if (copy_arrays and isinstance(parent, np.ndarray)) else parent,
            direct_links=direct_links.copy() if (copy_arrays and isinstance(direct_links, np.ndarray)) else direct_links,
            obstacles=obs_list,
            success_packets=int(success_packets),
            total_packets=int(total_packets),
        )


class VisualAdapter(ABC):
    @abstractmethod
    def on_simulation_start(self, initial_state: dict[str, Any]) -> None:
        pass

    @abstractmethod
    def on_frame(self, snapshot: NetworkSnapshot) -> None:
        pass

    @abstractmethod
    def on_simulation_end(self, final_results: dict[str, Any]) -> None:
        pass

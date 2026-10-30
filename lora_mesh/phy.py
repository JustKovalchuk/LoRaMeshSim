from dataclasses import dataclass, field
import math
from typing import Optional


@dataclass
class LoRaRadioProfile:
    v_supply: float = 3.3
    tx_currents: dict[int, float] = field(
        default_factory=lambda: {
            20: 0.120,
            17: 0.087,
            13: 0.029,
            7: 0.020,
        }
    )
    current_tx_power: int = 17
    i_rx_lna_on: float = 0.0115
    sf: int = 9
    bw: int = 125000
    cr: int = 1
    payload_len: int = 20
    preamble_len: int = 8
    receiver_sensitivity_dbm: float = -137.0
    snr_threshold_db: float = -7.5
    capture_threshold_db: float = 6.0

    @property
    def symbol_time(self) -> float:
        return (2 ** self.sf) / self.bw

    def calculate_toa(
        self,
        payload_len: Optional[int] = None,
        crc_enabled: bool = True,
        implicit_header: bool = False,
    ) -> float:
        p_len = self.payload_len if payload_len is None else payload_len
        t_sym = self.symbol_time

        de = 1 if t_sym > 0.016 else 0
        ih = 1 if implicit_header else 0
        crc = 1 if crc_enabled else 0

        numerator = 8 * p_len - 4 * self.sf + 28 + 16 * crc - 20 * ih
        denominator = 4 * (self.sf - 2 * de)
        payload_symb_nb = 8 + max(
            math.ceil(numerator / denominator) * (self.cr + 4),
            0,
        )

        t_preamble = (self.preamble_len + 4.25) * t_sym
        t_payload = payload_symb_nb * t_sym
        return t_preamble + t_payload

    def get_tx_current(self, tx_power_dbm: Optional[int] = None) -> float:
        pwr = self.current_tx_power if tx_power_dbm is None else tx_power_dbm
        return self.tx_currents.get(pwr, 0.087)

    def calculate_tx_energy(
        self,
        duration_s: Optional[float] = None,
        tx_power_dbm: Optional[int] = None,
        unit: str = "Joules",
    ) -> float:
        t = self.calculate_toa() if duration_s is None else duration_s
        i_tx = self.get_tx_current(tx_power_dbm)

        if unit == "Joules":
            return self.v_supply * i_tx * t
        return (i_tx * t * 1000.0) / 3600.0

    def calculate_rx_energy(
        self,
        duration_s: Optional[float] = None,
        unit: str = "Joules",
    ) -> float:
        t = self.calculate_toa() if duration_s is None else duration_s
        i_rx = self.i_rx_lna_on

        if unit == "Joules":
            return self.v_supply * i_rx * t
        return (i_rx * t * 1000.0) / 3600.0

    @classmethod
    def default_sx1276(cls) -> "LoRaRadioProfile":
        return cls()

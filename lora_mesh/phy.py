from dataclasses import dataclass, field
import math
from typing import Optional


@dataclass
class LoRaRadioProfile:
    v_supply: float = 3.3
    tx_currents: dict[int, float] = field(
        default_factory=lambda: {
            22: 0.118,
            20: 0.088,
            17: 0.058,
            14: 0.045,
            10: 0.032,
        }
    )
    current_tx_power: int = 17
    i_rx_lna_on: float = 0.0053
    sf: int = 9
    bw: int = 125000
    cr: int = 1
    payload_len: int = 20
    preamble_len: int = 8
    receiver_sensitivity_dbm: float = -131.0
    snr_threshold_db: float = -7.5
    capture_threshold_db: float = 6.0
    i_cad: float = 0.0046
    i_idle: float = 0.0006
    i_sleep: float = 0.00000016
    cad_symbols: float = 2.0
    cad_check_interval_s: float = 0.10
    cad_snr_margin_db: float = 1.5

    @property
    def symbol_time(self) -> float:
        return (2 ** self.sf) / self.bw

    @property
    def cad_duration(self) -> float:
        return self.cad_symbols * self.symbol_time

    @property
    def wor_preamble_len(self) -> int:
        required = math.ceil(
            (self.cad_check_interval_s + self.cad_duration) / self.symbol_time - 4.25
        )
        return max(self.preamble_len, required)

    def calculate_payload_symbols(
        self,
        payload_len: Optional[int] = None,
        crc_enabled: bool = True,
        implicit_header: bool = False,
    ) -> int:
        p_len = self.payload_len if payload_len is None else payload_len
        de = 1 if self.symbol_time > 0.016 else 0
        ih = 1 if implicit_header else 0
        crc = 1 if crc_enabled else 0
        numerator = 8 * p_len - 4 * self.sf + 28 + 16 * crc - 20 * ih
        denominator = 4 * (self.sf - 2 * de)
        return 8 + max(math.ceil(numerator / denominator) * (self.cr + 4), 0)

    def calculate_toa(
        self,
        payload_len: Optional[int] = None,
        crc_enabled: bool = True,
        implicit_header: bool = False,
        preamble_len: Optional[int] = None,
    ) -> float:
        pre_len = self.preamble_len if preamble_len is None else preamble_len
        t_sym = self.symbol_time
        payload_symb_nb = self.calculate_payload_symbols(
            payload_len=payload_len,
            crc_enabled=crc_enabled,
            implicit_header=implicit_header,
        )
        t_preamble = (pre_len + 4.25) * t_sym
        t_payload = payload_symb_nb * t_sym
        return t_preamble + t_payload

    def get_tx_current(self, tx_power_dbm: Optional[int] = None) -> float:
        pwr = self.current_tx_power if tx_power_dbm is None else tx_power_dbm
        return self.tx_currents.get(pwr, 0.058)

    def _convert_charge_to_unit(self, charge_coulombs: float, unit: str) -> float:
        if unit == "Joules":
            return self.v_supply * charge_coulombs
        return (charge_coulombs * 1000.0) / 3600.0

    def calculate_tx_energy(
        self,
        duration_s: Optional[float] = None,
        tx_power_dbm: Optional[int] = None,
        unit: str = "Joules",
    ) -> float:
        t = self.calculate_toa() if duration_s is None else duration_s
        i_tx = self.get_tx_current(tx_power_dbm)
        return self._convert_charge_to_unit(i_tx * t, unit)

    def calculate_rx_energy(
        self,
        duration_s: Optional[float] = None,
        unit: str = "Joules",
    ) -> float:
        t = self.calculate_toa() if duration_s is None else duration_s
        return self._convert_charge_to_unit(self.i_rx_lna_on * t, unit)

    def calculate_cad_energy(
        self,
        duration_s: Optional[float] = None,
        unit: str = "Joules",
    ) -> float:
        t = self.cad_duration if duration_s is None else duration_s
        return self._convert_charge_to_unit(self.i_cad * t, unit)

    def calculate_idle_energy(
        self,
        duration_s: float,
        unit: str = "Joules",
    ) -> float:
        return self._convert_charge_to_unit(self.i_idle * duration_s, unit)

    def calculate_sleep_energy(
        self,
        duration_s: float,
        unit: str = "Joules",
    ) -> float:
        return self._convert_charge_to_unit(self.i_sleep * duration_s, unit)

    def calculate_total_energy(
        self,
        t_tx: float,
        t_rx: float,
        t_cad: float = 0.0,
        t_idle: float = 0.0,
        t_sleep: float = 0.0,
        tx_power_dbm: Optional[int] = None,
        unit: str = "Joules",
    ) -> float:
        i_tx = self.get_tx_current(tx_power_dbm)
        total_charge = (
            i_tx * t_tx
            + self.i_rx_lna_on * t_rx
            + self.i_cad * t_cad
            + self.i_idle * t_idle
            + self.i_sleep * t_sleep
        )
        return self._convert_charge_to_unit(total_charge, unit)

    @classmethod
    def default_sx1262(cls) -> "LoRaRadioProfile":
        return cls()

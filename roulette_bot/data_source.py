"""Pluggable data source abstractions for live and simulated roulette feeds."""

from abc import ABC, abstractmethod
import hashlib
import random
import time
from typing import Callable, List, Optional

from .models import UserBet


class DataSource(ABC):
    """Abstract interface for receiving live bets and spin outcomes."""

    @abstractmethod
    def poll_user_bets(self, bet_start_ms: int, now_ms: int) -> List[UserBet]:
        """Return any newly arrived user bets since the last poll."""

    @abstractmethod
    def notify_spin_started(self, cycle_number: int, spin_start_ms: int) -> None:
        """Hook called when the 20s betting window closes and spin begins."""

    @abstractmethod
    def fetch_winning_number(
        self,
        cycle_number: int,
        bet_start_ms: int,
        spin_start_ms: int,
        result_ts_ms: int,
    ) -> int:
        """Return the winning pocket (0-36) for the current cycle."""


class SimulatedDataSource(DataSource):
    """Simulates live user bets and configurable server RNG modes for testing."""

    def __init__(self, rng_mode: str = "time_lcg", seed_offset_ms: int = 120) -> None:
        self.rng_mode = rng_mode
        self.seed_offset_ms = seed_offset_ms
        self._sys_rng = random.SystemRandom()
        self._last_bet_poll_ms = 0
        self._cycle_bet_count = 0

    def poll_user_bets(self, bet_start_ms: int, now_ms: int) -> List[UserBet]:
        if now_ms <= self._last_bet_poll_ms:
            return []
        self._last_bet_poll_ms = now_ms

        bets: List[UserBet] = []
        # Simulate 0-2 user bets arriving per poll tick
        count = self._sys_rng.choice([0, 1, 1, 2])
        for _ in range(count):
            self._cycle_bet_count += 1
            bets.append(
                UserBet(
                    user_id=f"usr_{self._sys_rng.randint(100, 149)}",
                    number=self._sys_rng.randint(0, 36),
                    timestamp_ms=now_ms,
                )
            )
        return bets

    def notify_spin_started(self, cycle_number: int, spin_start_ms: int) -> None:
        self._cycle_bet_count = 0

    def fetch_winning_number(
        self,
        cycle_number: int,
        bet_start_ms: int,
        spin_start_ms: int,
        result_ts_ms: int,
    ) -> int:
        seed_ms = spin_start_ms + self.seed_offset_ms

        if self.rng_mode == "time_mt":
            # Python Mersenne Twister seeded with millisecond timestamp
            return random.Random(seed_ms).randint(0, 36)

        if self.rng_mode == "time_lcg":
            # Classic glibc-style LCG seeded with millisecond timestamp
            state = (1103515245 * seed_ms + 12345) & 0x7FFFFFFF
            return (state >> 16) % 37

        if self.rng_mode == "time_xorshift":
            # XorShift64/128-style bit-mix seeded with millisecond timestamp
            x = (seed_ms & 0xFFFFFFFFFFFFFFFF) or 1
            x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
            x ^= (x >> 7) & 0xFFFFFFFFFFFFFFFF
            x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
            return x % 37

        if self.rng_mode == "time_sha256":
            digest = hashlib.sha256(str(seed_ms).encode("utf-8")).digest()
            return int.from_bytes(digest[:4], "big") % 37

        return self._sys_rng.randint(0, 36)


class WebSocketDataSource(DataSource):
    """Template adapter for connecting a live WebSocket/REST feed into LiveCycleEngine."""

    def __init__(
        self,
        ws_url: str,
        on_message: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self.ws_url = ws_url
        self.on_message = on_message
        self._bet_buffer: List[UserBet] = []
        self._latest_result: Optional[int] = None

    def push_incoming_bet(self, user_id: str, number: int, timestamp_ms: Optional[int] = None) -> None:
        """Called by your WebSocket listener thread/coroutine when a bet event arrives."""
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        self._bet_buffer.append(UserBet(user_id=user_id, number=number, timestamp_ms=ts))

    def push_winning_number(self, number: int) -> None:
        """Called by your WebSocket listener when the server broadcasts the winning pocket."""
        self._latest_result = number

    def poll_user_bets(self, bet_start_ms: int, now_ms: int) -> List[UserBet]:
        drained = self._bet_buffer[:]
        self._bet_buffer.clear()
        return drained

    def notify_spin_started(self, cycle_number: int, spin_start_ms: int) -> None:
        self._latest_result = None

    def fetch_winning_number(
        self,
        cycle_number: int,
        bet_start_ms: int,
        spin_start_ms: int,
        result_ts_ms: int,
    ) -> int:
        if self._latest_result is None:
            raise TimeoutError(
                f"No winning number received from WebSocket ({self.ws_url}) for cycle {cycle_number}."
            )
        return self._latest_result

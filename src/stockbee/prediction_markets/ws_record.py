from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import websockets

from .polymarket_api import BinaryMarket, select_markets

WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"


class JsonlSink:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self._run = datetime.now(timezone.utc).strftime("%H%M%S")
        self._day: str | None = None
        self._f = None

    def write(self, record: dict) -> None:
        self.write_line(json.dumps(record, separators=(",", ":")))

    def write_raw(self, t: float, raw: str) -> None:
        for frame in raw.split("\n"):
            if frame.strip():
                self.write_line(f'{{"t":{t},"kind":"ws","msg":{frame}}}')

    def write_line(self, line: str) -> None:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if day != self._day:
            self.close()
            self._day, self._f = day, gzip.open(self.out_dir / f"{day}-{self._run}.jsonl.gz", "at", compresslevel=1)
        self._f.write(line + "\n")

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def _tokens(markets: list[BinaryMarket]) -> set[str]:
    return {t for m in markets for t in m.token_ids}


async def _ping(ws) -> None:
    while True:
        await asyncio.sleep(10)
        await ws.send("PING")


async def record(n_markets: int, duration_s: float, out_dir: Path, reselect_s: float) -> None:
    sink = JsonlSink(out_dir)
    deadline = time.time() + duration_s
    while time.time() < deadline:
        try:
            markets = await asyncio.to_thread(select_markets, n_markets)
            sink.write({"t": time.time(), "kind": "markets", "markets": [m.to_json() for m in markets]})
            subscribed = _tokens(markets)
            async with websockets.connect(WS_URL, max_size=None, ping_interval=None) as ws:
                await ws.send(json.dumps({"assets_ids": sorted(subscribed), "type": "market"}))
                pinger = asyncio.create_task(_ping(ws))
                next_reselect = time.time() + reselect_s
                pending = None
                try:
                    while time.time() < deadline:
                        timeout = max(0.1, min(next_reselect, deadline) - time.time())
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                        except asyncio.TimeoutError:
                            raw = None
                        if raw is not None and raw != "PONG":
                            sink.write_raw(time.time(), raw)
                        if pending is None and time.time() >= next_reselect:
                            pending = asyncio.create_task(asyncio.to_thread(select_markets, n_markets))
                        if pending is not None and pending.done():
                            markets, pending = pending.result(), None
                            next_reselect = time.time() + reselect_s
                            sink.write({"t": time.time(), "kind": "markets", "markets": [m.to_json() for m in markets]})
                            new = _tokens(markets) - subscribed
                            if new:
                                await ws.send(json.dumps({"operation": "subscribe", "assets_ids": sorted(new)}))
                                subscribed |= new
                finally:
                    pinger.cancel()
                    if pending is not None:
                        pending.cancel()
        except (OSError, ValueError, websockets.WebSocketException) as e:
            sink.write({"t": time.time(), "kind": "error", "error": repr(e)})
            await asyncio.sleep(2)
    sink.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Record the public Polymarket market WebSocket (read-only).")
    p.add_argument("--markets", type=int, default=60)
    p.add_argument("--duration", type=float, default=150, help="minutes")
    p.add_argument("--reselect", type=float, default=60, help="seconds between market re-selection")
    p.add_argument("--out", type=Path, default=Path("data/raw/polymarket_ws"))
    a = p.parse_args(argv)
    asyncio.run(record(a.markets, a.duration * 60, a.out, a.reselect))


if __name__ == "__main__":
    main()

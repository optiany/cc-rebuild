"""Durable 5-field Cron Scheduler with at-least-once delivery (s12 + s15)."""

from __future__ import annotations

import json
import os
import random
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class CronJob:
    id: str
    cron: str
    prompt: str
    recurring: bool
    durable: bool
    pending_delivery: bool = False


def _cron_field_matches(field: str, value: int) -> bool:
    if field == "*":
        return True
    if field.startswith("*/"):
        step = int(field[2:])
        return step > 0 and value % step == 0
    if "," in field:
        return any(_cron_field_matches(part.strip(), value) for part in field.split(","))
    if "-" in field:
        lo, hi = field.split("-", 1)
        return int(lo) <= value <= int(hi)
    return value == int(field)


def cron_matches(cron_expr: str, dt: datetime) -> bool:
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        return False
    minute, hour, dom, month, dow = fields
    dow_val = (dt.weekday() + 1) % 7
    m = _cron_field_matches(minute, dt.minute)
    h = _cron_field_matches(hour, dt.hour)
    dom_ok = _cron_field_matches(dom, dt.day)
    month_ok = _cron_field_matches(month, dt.month)
    dow_ok = _cron_field_matches(dow, dow_val)
    if not (m and h and month_ok):
        return False
    if dom == "*" and dow == "*":
        return True
    if dom == "*":
        return dow_ok
    if dow == "*":
        return dom_ok
    return dom_ok or dow_ok


def _validate_cron_field(field: str, lo: int, hi: int) -> str | None:
    if field == "*":
        return None
    if field.startswith("*/"):
        step = field[2:]
        if not step.isdigit() or int(step) <= 0:
            return f"Invalid step: {field}"
        return None
    if "," in field:
        for part in field.split(","):
            err = _validate_cron_field(part.strip(), lo, hi)
            if err:
                return err
        return None
    if "-" in field:
        left, right = field.split("-", 1)
        if not left.isdigit() or not right.isdigit():
            return f"Invalid range: {field}"
        a, b = int(left), int(right)
        if a < lo or a > hi or b < lo or b > hi:
            return f"Range {field} out of bounds [{lo}-{hi}]"
        if a > b:
            return f"Range start > end: {field}"
        return None
    if not field.isdigit():
        return f"Invalid field: {field}"
    value = int(field)
    if value < lo or value > hi:
        return f"Value {value} out of bounds [{lo}-{hi}]"
    return None


def validate_cron(cron_expr: str) -> str | None:
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        return f"Expected 5 fields, got {len(fields)}"
    bounds = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]
    names = ["minute", "hour", "day-of-month", "month", "day-of-week"]
    for field, (lo, hi), name in zip(fields, bounds, names):
        err = _validate_cron_field(field, lo, hi)
        if err:
            return f"{name}: {err}"
    return None


class CronScheduler:
    """Manages durable & session cron jobs and delivers fired prompts to the loop."""

    def __init__(self, durable_path: Path):
        """先加载任务，单次运行也能看到已有任务。start 仅负责启动线程。"""
        self.durable_path = durable_path
        self.jobs: dict[str, CronJob] = {}
        self.queue: list[CronJob] = []
        self.lock = threading.RLock()
        self._last_fired: dict[str, str] = {}
        self._started = False
        self.load_durable()
        self._stop_event = threading.Event()

    def save_durable(self) -> None:
        with self.lock:
            durable = [asdict(job) for job in self.jobs.values() if job.durable]
            self.durable_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.durable_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(durable, indent=2), encoding="utf-8")
            os.replace(tmp, self.durable_path)

    def load_durable(self) -> None:
        if not self.durable_path.exists():
            return
        try:
            with self.lock:
                for item in json.loads(
                    self.durable_path.read_text(encoding="utf-8")
                ):
                    job = CronJob(**item)
                    if not validate_cron(job.cron):
                        self.jobs[job.id] = job
                        if job.pending_delivery:
                            self.queue.append(job)
        except Exception:
            pass

    def schedule(
        self,
        cron: str,
        prompt: str,
        recurring: bool = True,
        durable: bool = True,
    ) -> CronJob | str:
        err = validate_cron(cron)
        if err:
            return err
        job = CronJob(
            id=f"cron_{random.randint(0, 999999):06d}",
            cron=cron,
            prompt=prompt,
            recurring=recurring,
            durable=durable,
        )
        with self.lock:
            self.jobs[job.id] = job
            if durable:
                self.save_durable()
        return job

    def cancel(self, job_id: str) -> str:
        with self.lock:
            job = self.jobs.pop(job_id, None)
            self.queue[:] = [q for q in self.queue if q.id != job_id]
            if job and job.durable:
                self.save_durable()
        if not job:
            return f"Job {job_id} not found"
        return f"Cancelled {job_id}"

    def list_formatted(self) -> str:
        with self.lock:
            items = list(self.jobs.values())
        if not items:
            return "No cron jobs."
        return "\n".join(
            f"  {job.id}: '{job.cron}' -> {job.prompt[:40]} "
            f"[{'recurring' if job.recurring else 'one-shot'}, "
            f"{'durable' if job.durable else 'session'}]"
            for job in items
        )

    def _enqueue_due(self, job: CronJob) -> None:
        if not job.recurring:
            job.pending_delivery = True
            try:
                if job.durable:
                    self.save_durable()
            except Exception:
                job.pending_delivery = False
                raise
        self.queue.append(job)

    def tick(self, now: datetime | None = None) -> None:
        now = now or datetime.now()
        marker = now.strftime("%Y-%m-%d %H:%M")
        with self.lock:
            for job in list(self.jobs.values()):
                try:
                    if job.pending_delivery:
                        continue
                    if (
                        cron_matches(job.cron, now)
                        and self._last_fired.get(job.id) != marker
                    ):
                        self._enqueue_due(job)
                        self._last_fired[job.id] = marker
                except Exception as exc:
                    print(f"  \033[31m[cron error] {job.id}: {exc}\033[0m")

    def peek_queue(self) -> list[CronJob]:
        with self.lock:
            return list(self.queue)

    def consume_queue(self) -> list[CronJob]:
        with self.lock:
            fired = list(self.queue)
            self.queue.clear()
        return fired

    def acknowledge(self, jobs: list[CronJob]) -> None:
        """Delete one-shot jobs only after the LLM call accepts their prompts."""
        durable_changed = False
        with self.lock:
            for job in jobs:
                current = self.jobs.get(job.id)
                if current and not current.recurring and current.pending_delivery:
                    self.jobs.pop(job.id, None)
                    durable_changed = durable_changed or current.durable
            if durable_changed:
                self.save_durable()

    def restore(self, jobs: list[CronJob]) -> None:
        """Re-queue unacknowledged jobs if the LLM call fails."""
        with self.lock:
            queued_ids = {j.id for j in self.queue}
            for job in jobs:
                current = self.jobs.get(job.id)
                if current and current.id not in queued_ids:
                    self.queue.append(current)
                    queued_ids.add(current.id)

    def start(self) -> None:
        with self.lock:
            if self._started:
                return
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.wait(1.0):
                    self.tick()

            threading.Thread(target=_loop, daemon=True).start()
            self._started = True

    def stop(self) -> None:
        self._stop_event.set()

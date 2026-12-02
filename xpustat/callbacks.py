"""
callbacks.py — log device metrics from training frameworks.

Each callback samples the devices on a timer (never on the training thread)
and, at the framework's logging points, writes the flat metrics from
:func:`xpustat.monitor.flatten` to the sinks you choose:

* ``tensorboard``: a ``torch.utils.tensorboard.SummaryWriter`` (or a log dir)
* ``wandb``: ``wandb.log`` on the active run
* ``mlflow``: ``mlflow.log_metrics`` on the active run
* ``print``: one line per logging point
* any callable ``(metrics: dict, step: int) -> None``

Nothing here imports a framework at module load; a callback that cannot
find its framework raises at construction with the install hint.

::

    from transformers import Trainer
    from xpustat.callbacks import HFTrainerCallback
    trainer = Trainer(..., callbacks=[HFTrainerCallback(sinks=["tensorboard"], interval=5)])

    import lightning as L
    from xpustat.callbacks import LightningCallback
    L.Trainer(callbacks=[LightningCallback(sinks=["wandb"])])

    from xpustat.callbacks import KerasCallback
    model.fit(x, y, callbacks=[KerasCallback(sinks=["print"], every_n_batches=50)])
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from ._monitor import Monitor, flatten

Sink = Union[str, Callable[[Dict[str, float], int], None], Any]


class MetricLogger:
    """Samples on a timer; :meth:`log` writes the latest sample to the sinks."""

    def __init__(self, sinks: Sequence[Sink] = ("print",), interval: float = 5.0, include_cpu: bool = False,
                 vendors: Optional[List[str]] = None, prefix: str = "xpustat", fields: Optional[List[str]] = None,
                 query: Optional[Callable[[], Any]] = None) -> None:
        self.prefix = prefix
        self.fields = fields
        self.monitor = Monitor(interval=interval, keep=100, include_cpu=include_cpu, vendors=vendors, query=query)
        self._sinks: List[Callable[[Dict[str, float], int], None]] = [self._resolve(s) for s in sinks]
        self.logged = 0

    def _resolve(self, sink: Sink) -> Callable[[Dict[str, float], int], None]:
        if callable(sink) and not isinstance(sink, str):
            return sink
        if hasattr(sink, "add_scalar"):  # a SummaryWriter instance
            w = sink
            return lambda m, step: [w.add_scalar(k, v, step) for k, v in m.items()]
        if sink == "print":
            return lambda m, step: print(f"[xpustat step {step}] " + "  ".join(f"{k.split('/', 1)[1]}={v:g}" for k, v in m.items()))
        if sink == "tensorboard" or (isinstance(sink, str) and sink.startswith("tensorboard:")):
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise ImportError("sinks=['tensorboard'] needs torch and tensorboard: pip install tensorboard") from exc
            logdir = sink.split(":", 1)[1] if ":" in sink else None
            w = SummaryWriter(logdir) if logdir else SummaryWriter()
            return lambda m, step: [w.add_scalar(k, v, step) for k, v in m.items()]
        if sink == "wandb":
            try:
                import wandb
            except ImportError as exc:
                raise ImportError("sinks=['wandb'] needs wandb: pip install wandb") from exc
            return lambda m, step: wandb.log(m, step=step)
        if sink == "mlflow":
            try:
                import mlflow
            except ImportError as exc:
                raise ImportError("sinks=['mlflow'] needs mlflow: pip install mlflow") from exc
            # mlflow forbids '/' in some backends only for params; metric names allow it
            return lambda m, step: mlflow.log_metrics(m, step=step)
        raise ValueError(f"unknown sink {sink!r}; use 'print', 'tensorboard[:dir]', 'wandb', 'mlflow', "
                         "a SummaryWriter or a callable(metrics, step)")

    def start(self) -> None:
        self.monitor.start()
        if self.monitor.latest is None:
            self.monitor.sample()

    def stop(self) -> None:
        self.monitor.stop()

    def metrics(self) -> Dict[str, float]:
        stats = self.monitor.latest
        return flatten(stats, prefix=self.prefix, fields=self.fields) if stats is not None else {}

    def log(self, step: int, extra: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        m = self.metrics()
        if extra:
            m.update(extra)
        if m:
            for sink in self._sinks:
                try:
                    sink(m, step)
                except Exception:
                    pass  # a logging sink must never stop a training run
            self.logged += 1
        return m

    def summary(self) -> dict:
        return self.monitor.summary()


# -- Hugging Face transformers -------------------------------------------------

def _hf_base():
    try:
        from transformers import TrainerCallback
    except ImportError as exc:
        raise ImportError("HFTrainerCallback needs transformers: pip install transformers") from exc
    return TrainerCallback


class HFTrainerCallback:
    """
    ``transformers.TrainerCallback`` logging device metrics at every ``on_log``
    and the run summary at ``on_train_end`` (as ``xpustat/summary/...`` metrics).

    Constructed as a real ``TrainerCallback`` subclass at call time, so this
    module imports without transformers installed.
    """

    def __new__(cls, sinks: Sequence[Sink] = ("print",), interval: float = 5.0, **kw):
        Base = _hf_base()
        logger = MetricLogger(sinks=sinks, interval=interval, **kw)

        class _Callback(Base):  # type: ignore[misc,valid-type]
            xpustat = logger

            def on_train_begin(self, args, state, control, **kwargs):
                logger.start()

            def on_log(self, args, state, control, logs=None, **kwargs):
                logger.log(int(state.global_step))

            def on_train_end(self, args, state, control, **kwargs):
                logger.log(int(state.global_step), extra=_summary_metrics(logger))
                logger.stop()

        _Callback.__name__ = "XPUStatTrainerCallback"
        return _Callback()


# -- PyTorch Lightning -----------------------------------------------------------

def _lightning_base():
    for mod in ("lightning.pytorch.callbacks", "pytorch_lightning.callbacks"):
        try:
            return __import__(mod, fromlist=["Callback"]).Callback
        except ImportError:
            continue
    raise ImportError("LightningCallback needs lightning: pip install lightning")


def _check_every(n: int) -> None:
    if n < 1:
        raise ValueError(f"every_n_batches must be at least 1, got {n!r}")


class LightningCallback:
    """Lightning ``Callback`` logging through ``trainer.logger`` or the given sinks every *every_n_batches*."""

    def __new__(cls, sinks: Sequence[Sink] = (), interval: float = 5.0, every_n_batches: int = 50, **kw):
        _check_every(every_n_batches)
        Base = _lightning_base()
        logger = MetricLogger(sinks=sinks or ("print",), interval=interval, **kw) if sinks else None
        plain = MetricLogger(sinks=(), interval=interval, **kw)

        class _Callback(Base):  # type: ignore[misc,valid-type]
            xpustat = logger or plain

            def on_train_start(self, trainer, pl_module):
                (logger or plain).start()

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                if batch_idx % every_n_batches:
                    return
                step = int(getattr(trainer, "global_step", batch_idx))
                if logger is not None:
                    logger.log(step)
                else:
                    m = plain.metrics()
                    if m and getattr(trainer, "logger", None) is not None:
                        try:
                            trainer.logger.log_metrics(m, step=step)
                        except Exception:
                            pass

            def on_train_end(self, trainer, pl_module):
                (logger or plain).stop()

        _Callback.__name__ = "XPUStatLightningCallback"
        return _Callback()


# -- Keras -------------------------------------------------------------------------

def _keras_base():
    for mod in ("keras.callbacks", "tensorflow.keras.callbacks"):
        try:
            return __import__(mod, fromlist=["Callback"]).Callback
        except ImportError:
            continue
    raise ImportError("KerasCallback needs keras: pip install keras")


class KerasCallback:
    """Keras ``Callback`` logging every *every_n_batches* and adding the metrics to ``logs`` at epoch end."""

    def __new__(cls, sinks: Sequence[Sink] = ("print",), interval: float = 5.0, every_n_batches: int = 50, **kw):
        _check_every(every_n_batches)
        Base = _keras_base()
        logger = MetricLogger(sinks=sinks, interval=interval, **kw)

        class _Callback(Base):  # type: ignore[misc,valid-type]
            xpustat = logger

            def on_train_begin(self, logs=None):
                logger.start()
                self._step = 0

            def on_train_batch_end(self, batch, logs=None):
                self._step += 1
                if self._step % every_n_batches == 0:
                    logger.log(self._step)

            def on_epoch_end(self, epoch, logs=None):
                if logs is not None:
                    logs.update(logger.metrics())

            def on_train_end(self, logs=None):
                logger.stop()

        _Callback.__name__ = "XPUStatKerasCallback"
        return _Callback()


def _summary_metrics(logger: MetricLogger) -> Dict[str, float]:
    s = logger.summary()
    out: Dict[str, float] = {}
    for name in ("peak_mem_used_mb", "mean_util_pct", "peak_temp_c", "mean_power_w"):
        for dev, v in (s.get(name) or {}).items():
            out[f"{logger.prefix}/summary/{dev}/{name}"] = v
    return out

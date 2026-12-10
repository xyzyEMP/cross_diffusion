import unittest
from concurrent.futures import Future
from unittest.mock import patch

from datasets import nuplan_parallel


class _Future:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error

    def result(self):
        if self.error:
            raise self.error
        return self.value


class _Pool:
    def __init__(self, *, max_workers, mp_context, initializer, initargs):
        self.max_workers = max_workers
        self.initializer = initializer
        self.initargs = initargs
        self.submitted = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, fn, scenario):
        self.submitted += 1
        return _Future((scenario, scenario))


class _Progress:
    def __init__(self, total):
        self.total = total

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self, count):
        pass


class _Processor:
    _save_dir = "out"

    def __init__(self):
        self.writes = []

    def save_to_disk(self, directory, data):
        self.writes.append((directory, data))


class NuplanParallelTests(unittest.TestCase):
    def run_mocked(self, scenarios, workers, submit):
        pools = []

        def pool_factory(**kwargs):
            pool = _Pool(**kwargs)
            pool.submit = lambda fn, scenario: submit(pool, scenario)
            pools.append(pool)
            return pool

        with patch.object(nuplan_parallel, "ProcessPoolExecutor", pool_factory), \
             patch.object(nuplan_parallel, "tqdm", _Progress):
            processor = _Processor()
            nuplan_parallel.parallel_work(processor, scenarios, object(), workers)
        return processor, pools

    def test_submission_is_bounded(self):
        workers = 3
        in_flight = 0
        peak = 0

        def submit(pool, scenario):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            future = _Future((scenario, scenario))
            original_result = future.result

            def result():
                nonlocal in_flight
                in_flight -= 1
                return original_result()

            future.result = result
            return future

        self.run_mocked(range(1000), workers, submit)
        self.assertLessEqual(peak, 2 * workers)

    def test_results_write_in_input_order_and_duplicate_names_overwrite(self):
        futures = []
        completed = []

        def submit(pool, scenario):
            future = Future()
            futures.append((future, scenario))
            if len(futures) == 3:
                for pending, (name, value) in reversed(futures):
                    pending.set_result({"name": name, "value": value})
                    completed.append(value)
            return future

        processor, _ = self.run_mocked(
            [("same", 1), ("middle", 2), ("same", 3)], 2,
            submit,
        )
        self.assertEqual(completed, [3, 2, 1])
        self.assertEqual([data["name"] for _, data in processor.writes], ["same", "middle", "same"])
        final_files = {}
        for _, data in processor.writes:
            final_files[data["name"]] = data["value"]
        self.assertEqual(final_files["same"], 3)

    def test_worker_error_propagates_and_later_results_are_not_written(self):
        def submit(pool, scenario):
            return _Future((scenario, scenario), RuntimeError("worker failed")) if scenario == 0 else _Future((scenario, scenario))

        processor = _Processor()
        with patch.object(nuplan_parallel, "ProcessPoolExecutor", lambda **kwargs: _Pool(**kwargs)), \
             patch.object(nuplan_parallel, "tqdm", _Progress), \
             self.assertRaisesRegex(RuntimeError, "worker failed"):
            pool = _Pool(max_workers=2, mp_context=None, initializer=None, initargs=())
            pool.submit = lambda fn, scenario: submit(pool, scenario)
            with patch.object(nuplan_parallel, "ProcessPoolExecutor", lambda **kwargs: pool):
                nuplan_parallel.parallel_work(processor, [0, 1], object(), 1)
        self.assertEqual(processor.writes, [])

    def test_workers_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            nuplan_parallel.parallel_work(_Processor(), [], object(), 0)


if __name__ == "__main__":
    unittest.main()

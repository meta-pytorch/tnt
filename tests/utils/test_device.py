#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from collections import defaultdict, namedtuple
from dataclasses import dataclass, field
from unittest import mock

import torch
from torchtnt.utils.device import (
    copy_data_to_device,
    get_device_from_env,
    get_nvidia_smi_gpu_stats,
    get_psutil_cpu_stats,
)


_Pair = namedtuple("_Pair", ["first", "second"])


@dataclass
class _Batch:
    inputs: torch.Tensor
    targets: torch.Tensor = field(init=False)


class DeviceTest(unittest.TestCase):
    def test_get_cpu_device(self) -> None:
        device = get_device_from_env()
        self.assertEqual(device.type, "cpu")
        self.assertEqual(device.index, None)

    def test_get_cpu_stats(self) -> None:
        """Get CPU stats, check that values are populated."""
        cpu_stats = get_psutil_cpu_stats()
        # Check that percentages are between 0 and 100
        self.assertGreaterEqual(cpu_stats["cpu_vm_percent"], 0)
        self.assertLessEqual(cpu_stats["cpu_vm_percent"], 100)
        self.assertGreaterEqual(cpu_stats["cpu_percent"], 0)
        self.assertLessEqual(cpu_stats["cpu_percent"], 100)
        self.assertGreaterEqual(cpu_stats["cpu_swap_percent"], 0)
        self.assertLessEqual(cpu_stats["cpu_swap_percent"], 100)

    def test_get_gpu_stats(self) -> None:
        """Get Nvidia GPU stats, check that values are populated."""
        device = torch.device("cuda:0")

        with mock.patch("shutil.which"), mock.patch(
            "torchtnt.utils.device.subprocess.run"
        ) as subprocess_run_mock:
            subprocess_run_mock.return_value.stdout = "0, 0, 0, 2, 16273, 38, 15"
            gpu_stats = get_nvidia_smi_gpu_stats(device)

        # Check that percentages are between 0 and 100
        self.assertGreaterEqual(gpu_stats["utilization_gpu_percent"], 0)
        self.assertLessEqual(gpu_stats["utilization_gpu_percent"], 100)
        self.assertGreaterEqual(gpu_stats["utilization_memory_percent"], 0)
        self.assertLessEqual(gpu_stats["utilization_memory_percent"], 100)
        self.assertGreaterEqual(gpu_stats["fan_speed_percent"], 0)
        self.assertLessEqual(gpu_stats["fan_speed_percent"], 100)

        # Check that values are greater than zero
        self.assertGreaterEqual(gpu_stats["memory_used_mb"], 0)
        self.assertGreaterEqual(gpu_stats["memory_free_mb"], 0)
        self.assertGreaterEqual(gpu_stats["temperature_gpu_celsius"], 0)
        self.assertGreaterEqual(gpu_stats["temperature_memory_celsius"], 0)

    def test_copy_data_to_device_records_nested_tensors_in_stream(self) -> None:
        """Every tensor copied, however deeply nested, is recorded in stream_to_record."""
        dataclass_batch = _Batch(inputs=torch.tensor([1]))
        dataclass_batch.targets = torch.tensor([2])
        tensor_defaultdict = defaultdict(torch.Tensor, {"a": torch.tensor([3])})
        data = {
            "tensor": torch.tensor([4]),
            "dict": {"inner": {"tensor": torch.tensor([5])}},
            "list": [torch.tensor([6]), [torch.tensor([7])]],
            "tuple": (torch.tensor([8]),),
            "named_tuple": _Pair(first=torch.tensor([9]), second=torch.tensor([10])),
            "dataclass": dataclass_batch,
            "defaultdict": tensor_defaultdict,
            "string": "unchanged",
        }
        expected = [
            data["tensor"],
            data["dict"]["inner"]["tensor"],
            data["list"][0],
            data["list"][1][0],
            data["tuple"][0],
            data["named_tuple"].first,
            data["named_tuple"].second,
            dataclass_batch.inputs,
            dataclass_batch.targets,
            tensor_defaultdict["a"],
        ]
        stream = mock.Mock(spec=torch.cuda.Stream)
        recorded: list[tuple[torch.Tensor, object]] = []

        def record_stream(tensor: torch.Tensor, recorded_stream: object) -> None:
            recorded.append((tensor, recorded_stream))

        with mock.patch.object(
            torch.Tensor, torch.Tensor.record_stream.__name__, new=record_stream
        ):
            # On CPU, `Tensor.to` returns the input tensor itself.
            copy_data_to_device(data, torch.device("cpu"), stream_to_record=stream)

        self.assertCountEqual(
            [id(tensor) for tensor, _ in recorded], [id(t) for t in expected]
        )
        self.assertTrue(all(s is stream for _, s in recorded))

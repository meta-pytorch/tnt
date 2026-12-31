#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import math
import os
import shutil
import tempfile
import unittest
from concurrent.futures import Future
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest import mock
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from pyre_extensions import none_throws
from torch import nn
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.default_planner import (
    DefaultLoadPlanner,
    DefaultSavePlanner,
)
from torch.distributed.checkpoint.metadata import Metadata, STATE_DICT_TYPE, StorageMeta
from torch.utils.data import DataLoader
from torchsnapshot.test_utils import assert_state_dict_eq, check_state_dict_eq
from torchtnt.framework._test_utils import (
    DummyAutoUnit,
    DummyEvalUnit,
    DummyMeanMetric,
    DummyMultiOptimUnit,
    DummyPredictUnit,
    DummyTrainUnit,
    generate_dummy_stateful_dataloader,
    generate_random_dataloader,
    get_dummy_predict_state,
    get_dummy_train_state,
)
from torchtnt.framework.callbacks._checkpoint_utils import _PHASE_DL_STATE_KEY_MAPPING
from torchtnt.framework.callbacks.checkpointer_types import (
    DataloaderTopologyRestoreMode,
    KnobOptions,
    RestoreOptions,
)
from torchtnt.framework.callbacks.dcp_saver import (
    _RankLocalStateful,
    DistributedCheckpointSaver,
)
from torchtnt.framework.evaluate import evaluate
from torchtnt.framework.fit import fit
from torchtnt.framework.predict import predict
from torchtnt.framework.state import ActivePhase, State
from torchtnt.framework.train import train
from torchtnt.utils.checkpoint import (
    BestCheckpointConfig,
    get_latest_checkpoint_path,
    Phase,
)
from torchtnt.utils.distributed import get_global_rank, spawn_multi_process
from torchtnt.utils.env import seed
from torchtnt.utils.test_utils import skip_if_not_distributed


class _SaveCompletionTrackingSaver(DistributedCheckpointSaver):
    def __init__(self, dirpath: str, *, async_checkpoint: bool) -> None:
        super().__init__(
            dirpath,
            save_every_n_train_steps=1,
            async_checkpoint=async_checkpoint,
            knob_options=KnobOptions(1),
        )
        self.completed_checkpoints: list[tuple[str, Metadata]] = []

    def _on_checkpoint_save_complete(
        self,
        checkpoint_id: str,
        metadata: Metadata,
    ) -> None:
        self.completed_checkpoints.append((checkpoint_id, metadata))


class _FailingSaveCompletionSaver(_SaveCompletionTrackingSaver):
    def _on_checkpoint_save_complete(
        self,
        checkpoint_id: str,
        metadata: Metadata,
    ) -> None:
        raise RuntimeError("checkpoint completion failed")


class DistributedCheckpointSaverTest(unittest.TestCase):
    def tearDown(self) -> None:
        # needed for github test, to reset WORLD_SIZE env var
        os.environ.pop("WORLD_SIZE", None)

    def test_provided_file_system_removes_surplus_checkpoints(self) -> None:
        # No rm_in_background, so removals go through rm synchronously.
        file_system = MagicMock(spec=["rm", "exists"])
        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=1,
                keep_last_n_checkpoints=1,
                file_system=file_system,
            )

            train(
                DummyTrainUnit(input_dim=2),
                generate_random_dataloader(num_samples=6, input_dim=2, batch_size=2),
                max_epochs=1,
                callbacks=[dcp_cb],
            )

            rotated = [
                f"{temp_dir}/epoch_0_train_step_1",
                f"{temp_dir}/epoch_0_train_step_2",
            ]
            self.assertEqual(
                file_system.rm.call_args_list,
                [mock.call(path, recursive=True) for path in rotated],
            )
            # The default file system was not used, so nothing was deleted.
            for path in rotated:
                self.assertTrue(os.path.isdir(path))

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp.save")
    def test_sync_save_exposes_completion_metadata(self, save: MagicMock) -> None:
        metadata = Metadata(state_dict_metadata={})
        save.return_value = metadata

        with tempfile.TemporaryDirectory() as temp_dir:
            saver = _SaveCompletionTrackingSaver(
                temp_dir,
                async_checkpoint=False,
            )
            unit = DummyTrainUnit(input_dim=2)
            unit.train_progress._num_steps_completed = 1

            saver.on_train_step_end(get_dummy_train_state(), unit)

            self.assertEqual(
                saver.completed_checkpoints,
                [(f"{temp_dir}/epoch_0_train_step_1", metadata)],
            )

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp.save")
    def test_sync_save_propagates_completion_failure(self, save: MagicMock) -> None:
        save.return_value = Metadata(state_dict_metadata={})

        with tempfile.TemporaryDirectory() as temp_dir:
            saver = _FailingSaveCompletionSaver(
                temp_dir,
                async_checkpoint=False,
            )
            unit = DummyTrainUnit(input_dim=2)
            unit.train_progress._num_steps_completed = 1

            with self.assertRaisesRegex(
                RuntimeError,
                "checkpoint completion failed",
            ):
                saver.on_train_step_end(get_dummy_train_state(), unit)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp.async_save")
    def test_async_save_exposes_completion_metadata(
        self,
        async_save: MagicMock,
    ) -> None:
        metadata = Metadata(state_dict_metadata={})
        upload: Future[Metadata] = Future()
        async_save.return_value = upload

        with tempfile.TemporaryDirectory() as temp_dir:
            saver = _SaveCompletionTrackingSaver(
                temp_dir,
                async_checkpoint=True,
            )
            unit = DummyTrainUnit(input_dim=2)
            unit.train_progress._num_steps_completed = 1

            saver.on_train_step_end(get_dummy_train_state(), unit)
            self.assertEqual(saver.completed_checkpoints, [])

            upload.set_result(metadata)
            saver._wait(log_warning=False)

            self.assertEqual(
                saver.completed_checkpoints,
                [(f"{temp_dir}/epoch_0_train_step_1", metadata)],
            )

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp.async_save")
    def test_async_save_propagates_completion_failure(
        self,
        async_save: MagicMock,
    ) -> None:
        upload: Future[Metadata] = Future()
        async_save.return_value = upload

        with tempfile.TemporaryDirectory() as temp_dir:
            saver = _FailingSaveCompletionSaver(
                temp_dir,
                async_checkpoint=True,
            )
            unit = DummyTrainUnit(input_dim=2)
            unit.train_progress._num_steps_completed = 1

            saver.on_train_step_end(get_dummy_train_state(), unit)
            upload.set_result(Metadata(state_dict_metadata={}))

            with self.assertRaisesRegex(
                RuntimeError,
                "checkpoint completion failed",
            ):
                saver._wait(log_warning=False)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp.async_save")
    def test_async_save_propagates_checkpoint_exception(
        self,
        async_save: MagicMock,
    ) -> None:
        upload: Future[Metadata] = Future()
        async_save.return_value = upload
        checkpoint_error = CheckpointException("checkpoint upload failed", {})

        with tempfile.TemporaryDirectory() as temp_dir:
            saver = _SaveCompletionTrackingSaver(temp_dir, async_checkpoint=True)
            unit = DummyTrainUnit(input_dim=2)
            unit.train_progress._num_steps_completed = 1

            saver.on_train_step_end(get_dummy_train_state(), unit)
            self.assertFalse(none_throws(saver._prev_snapshot).done())

            upload.set_exception(checkpoint_error)

            self.assertTrue(none_throws(saver._prev_snapshot).done())
            self.assertEqual(saver.completed_checkpoints, [])
            with self.assertRaises(CheckpointException) as raised:
                saver._wait(log_warning=False)
            self.assertIs(raised.exception, checkpoint_error)

    def test_save_restore(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2
        max_epochs = 2
        save_every_n_train_steps = 2

        my_unit = DummyTrainUnit(input_dim=input_dim)
        dataloader = generate_random_dataloader(dataset_len, input_dim, batch_size)
        expected_paths: List[str] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            expected_paths = [
                f"{temp_dir}/epoch_0_train_step_2",
                f"{temp_dir}/epoch_0_train_step_4",
                f"{temp_dir}/epoch_1_train_step_6",
                f"{temp_dir}/epoch_1_train_step_8",
                f"{temp_dir}/epoch_1_train_step_10",
            ]
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=save_every_n_train_steps,
                knob_options=KnobOptions(1),
            )

            saved_checkpoint_paths: List[str] = []

            def _checkpoint_save_callback(state: State, checkpoint_id: str) -> None:
                saved_checkpoint_paths.append(checkpoint_id)

            my_unit.on_checkpoint_save = _checkpoint_save_callback  # pyre-ignore

            train(my_unit, dataloader, max_epochs=max_epochs, callbacks=[dcp_cb])

            end_num_steps_completed = my_unit.train_progress.num_steps_completed
            self.assertEqual(saved_checkpoint_paths, expected_paths)
            dcp_cb.restore(expected_paths[0], my_unit)
            restored_num_steps_completed = my_unit.train_progress.num_steps_completed
            # A snapshot is saved every n steps
            # so the first snapshot's progress will be equal to save_every_n_train_steps
            self.assertNotEqual(restored_num_steps_completed, end_num_steps_completed)
            self.assertEqual(restored_num_steps_completed, save_every_n_train_steps)

    def test_resume_from_step_checkpoint_on_last_step_of_epoch(self) -> None:
        """End to end: a step-end checkpoint saved on an epoch's last step resumes on grid.

        The loader applies restored state lazily on its first batch, like
        ``torchdata.stateful_dataloader.StatefulDataLoader``. If the checkpoint carried
        the loader state of the finished epoch, the next epoch would start exhausted,
        complete with zero steps, and push the epoch counter one ahead.
        """
        max_steps_per_epoch = 2

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=max_steps_per_epoch,
                knob_options=KnobOptions(1),
            )
            train(
                DummyTrainUnit(input_dim=2),
                LazyResumeDataLoader(num_batches=max_steps_per_epoch),
                max_steps=max_steps_per_epoch,
                max_steps_per_epoch=max_steps_per_epoch,
                callbacks=[dcp_cb],
            )

            my_unit = DummyTrainUnit(input_dim=2)
            dataloader = LazyResumeDataLoader(num_batches=max_steps_per_epoch)
            dcp_cb.restore(
                os.path.join(temp_dir, f"epoch_0_train_step_{max_steps_per_epoch}"),
                my_unit,
                train_dataloader=dataloader,
            )
            self.assertEqual(my_unit.train_progress.num_steps_completed, 2)
            self.assertEqual(my_unit.train_progress.num_epochs_completed, 0)

            train(
                my_unit,
                dataloader,
                max_steps=6,
                max_steps_per_epoch=max_steps_per_epoch,
            )

        self.assertEqual(my_unit.train_progress.num_steps_completed, 6)
        self.assertEqual(my_unit.train_progress.num_epochs_completed, 3)
        self.assertEqual(dataloader.batches_per_epoch, [2, 2])

    def test_save_restore_dataloader_state(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2
        save_every_n_train_steps = 2
        max_steps = 3

        my_unit = DummyTrainUnit(input_dim=input_dim)
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(dataset_len, input_dim, batch_size)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=save_every_n_train_steps,
                knob_options=KnobOptions(1),
            )
            train(
                my_unit,
                stateful_dataloader,
                max_steps=max_steps,
                callbacks=[dcp_cb],
            )
            # state_dict has been called once on dataloader
            self.assertEqual(stateful_dataloader.state_dict_call_count, 1)
            self.assertEqual(stateful_dataloader.load_state_dict_call_count, 0)

            # restoring from first checkpoint, has dataloader in manifest
            dcp_cb.restore(
                temp_dir + f"/epoch_{0}_train_step_{save_every_n_train_steps}",
                my_unit,
                train_dataloader=stateful_dataloader,
            )
            # load_state_dict has been called once on dataloader
            self.assertEqual(stateful_dataloader.load_state_dict_call_count, 1)

            # restoring from last checkpoint (on train end), does not have dataloader state in manifest

            with self.assertLogs(level="WARNING") as log:
                dcp_cb.restore(
                    temp_dir + f"/epoch_{1}_train_step_{max_steps}",
                    my_unit,
                    train_dataloader=stateful_dataloader,
                )
                # load_state_dict is not called again on dataloader because there is no dataloader in manifest
                self.assertEqual(stateful_dataloader.load_state_dict_call_count, 1)
                self.assertEqual(
                    log.output[0],
                    "WARNING:torchtnt.framework.callbacks.dcp_saver:dataloader (train) was passed to `restore` but no dataloader exists in checkpoint metadata.",
                )

    def test_restore_from_latest(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2
        max_epochs = 1
        save_every_n_train_steps = 2
        expected_steps_per_epoch = math.ceil(dataset_len / batch_size)

        my_unit = DummyTrainUnit(input_dim=input_dim)
        dataloader = generate_random_dataloader(dataset_len, input_dim, batch_size)
        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=save_every_n_train_steps,
                knob_options=KnobOptions(1),
            )
            train(my_unit, dataloader, max_epochs=max_epochs, callbacks=[dcp_cb])

            with mock.patch(
                "torchtnt.framework.callbacks.dcp_saver.DistributedCheckpointSaver.restore"
            ) as mock_restore:
                restored = dcp_cb.restore_from_latest(temp_dir, my_unit, no_dist=True)
                self.assertIn(
                    temp_dir
                    + f"/epoch_{max_epochs}_train_step_{expected_steps_per_epoch}",
                    mock_restore.call_args.args,
                )
                self.assertTrue(restored)

    def test_save_restore_no_train_progress(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2
        max_epochs = 2
        expected_steps_per_epoch = math.ceil(dataset_len / batch_size)
        save_every_n_train_steps = 2

        my_unit = DummyTrainUnit(input_dim=input_dim)
        dataloader = generate_random_dataloader(dataset_len, input_dim, batch_size)
        expected_paths: List[str] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            cumulative_steps = 0
            for epoch in range(max_epochs):
                for _ in range(
                    save_every_n_train_steps,
                    expected_steps_per_epoch + 1,
                    save_every_n_train_steps,
                ):
                    cumulative_steps += save_every_n_train_steps
                    expected_paths.append(
                        os.path.join(
                            temp_dir, f"epoch_{epoch}_train_step_{cumulative_steps}"
                        )
                    )
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=save_every_n_train_steps,
                knob_options=KnobOptions(1),
            )
            train(my_unit, dataloader, max_epochs=max_epochs, callbacks=[dcp_cb])

            end_num_steps_completed = my_unit.train_progress.num_steps_completed
            self.assertGreater(len(expected_paths), 0)
            dcp_cb.restore(
                expected_paths[0],
                my_unit,
                restore_options=RestoreOptions(restore_train_progress=False),
            )
            restored_num_steps_completed = my_unit.train_progress.num_steps_completed
            # no train progress was restored so the progress after restoration should be the same as the progress before restoration
            self.assertEqual(restored_num_steps_completed, end_num_steps_completed)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_save_restore_no_optimizer_restore(self, mock_dist_cp: MagicMock) -> None:
        my_unit = DummyTrainUnit(input_dim=2)
        restore_options = RestoreOptions(restore_optimizers=False)
        DistributedCheckpointSaver.restore(
            path="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
        )
        app_state = mock_dist_cp.load.call_args.args[0]["app_state"].state_dict()
        self.assertNotIn("optimizer", app_state)
        DistributedCheckpointSaver.restore(path="path/to/snapshot", unit=my_unit)
        app_state = mock_dist_cp.load.call_args.args[0]["app_state"].state_dict()
        self.assertIn("optimizer", app_state)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_save_restore_no_lr_scheduler_restore(
        self, mock_dist_cp: MagicMock
    ) -> None:
        my_unit = DummyAutoUnit(module=nn.Linear(2, 3))
        restore_options = RestoreOptions(restore_lr_schedulers=False)
        DistributedCheckpointSaver.restore(
            path="path/to/snapshot", unit=my_unit, restore_options=restore_options
        )
        app_state = mock_dist_cp.load.call_args.args[0]["app_state"].state_dict()
        self.assertNotIn("lr_scheduler", app_state)
        DistributedCheckpointSaver.restore(path="path/to/snapshot", unit=my_unit)
        app_state = mock_dist_cp.load.call_args.args[0]["app_state"].state_dict()
        self.assertIn("lr_scheduler", app_state)

    @patch("torchtnt.framework.callbacks.dcp_saver._init_optim_state")
    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_save_restore_no_init_optim_state(
        self, _: MagicMock, mock_init_optim_state: MagicMock
    ) -> None:
        my_unit = DummyTrainUnit(input_dim=2)
        restore_options = RestoreOptions(init_optim_states=False)
        DistributedCheckpointSaver.restore(
            path="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
        )
        mock_init_optim_state.assert_not_called()

        DistributedCheckpointSaver.restore(
            path="path/to/snapshot",
            unit=my_unit,
            restore_options=RestoreOptions(),
        )
        mock_init_optim_state.assert_called()

    @skip_if_not_distributed
    def test_save_restore_ddp(self) -> None:
        spawn_multi_process(
            2,
            "cpu:gloo,cuda:gloo",
            self._save_restore_ddp,
        )

    @skip_if_not_distributed
    def test_collective_checkpoint_preserves_rank_local_dataloader_state(
        self,
    ) -> None:
        spawn_multi_process(
            2,
            "cpu:gloo,cuda:gloo",
            self._collective_checkpoint_preserves_rank_local_dataloader_state,
        )

    @staticmethod
    def _collective_checkpoint_preserves_rank_local_dataloader_state() -> None:
        rank = get_global_rank()
        dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2),
            some_data=rank,
        )
        state = get_dummy_predict_state(dataloader)
        state._active_phase = ActivePhase.PREDICT
        unit = DummyPredictUnit(input_dim=2)
        temp_dir = tempfile.mkdtemp() if rank == 0 else ""
        checkpointer = DistributedCheckpointSaver(
            temp_dir,
            save_every_n_predict_steps=1,
            knob_options=KnobOptions(
                use_collectives=True,
                preserve_rank_local_dataloader_state=True,
            ),
        )
        checkpoint_id = os.path.join(checkpointer.dirpath, "epoch_0_predict_step_1")

        try:
            checkpointer._checkpoint_impl(
                state=state,
                unit=unit,
                checkpoint_id=checkpoint_id,
                hook="on_predict_step_end",
            )

            dataloader.some_data = -1
            checkpointer.restore(
                checkpoint_id,
                unit,
                predict_dataloader=dataloader,
            )
            unittest.TestCase().assertEqual(dataloader.some_data, rank)
        finally:
            dist.barrier()
            if rank == 0:
                shutil.rmtree(temp_dir)

    @staticmethod
    def _save_restore_ddp() -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2
        max_epochs = 2
        save_every_n_epochs = 1
        seed(0)

        my_unit = DummyAutoUnit(module=torch.nn.Linear(input_dim, 2), strategy="ddp")
        dataloader = generate_random_dataloader(dataset_len, input_dim, batch_size)
        if get_global_rank() == 0:
            temp_dir = tempfile.mkdtemp()
        else:
            temp_dir = ""

        dcp_cb = DistributedCheckpointSaver(
            temp_dir,
            save_every_n_epochs=save_every_n_epochs,
            knob_options=KnobOptions(1),
        )
        temp_dir = dcp_cb.dirpath
        train(my_unit, dataloader, max_epochs=max_epochs, callbacks=[dcp_cb])
        tc = unittest.TestCase()
        try:
            my_new_unit = DummyAutoUnit(
                module=torch.nn.Linear(input_dim, 2), strategy="ddp"
            )
            optim_equal = check_state_dict_eq(
                # pyrefly: ignore [missing-attribute]
                my_new_unit.optimizer.state_dict(),
                # pyrefly: ignore [missing-attribute]
                my_unit.optimizer.state_dict(),
            )
            tc.assertFalse(optim_equal)
            module_equal = check_state_dict_eq(
                my_new_unit.module.state_dict(), my_unit.module.state_dict()
            )
            tc.assertFalse(module_equal)
            # get latest checkpoint
            ckpt_path = os.path.join(temp_dir, f"epoch_{max_epochs}_train_step_10")
            dcp_cb.restore(ckpt_path, my_new_unit)

            assert_state_dict_eq(
                # pyrefly: ignore [missing-attribute]
                tc,
                # pyrefly: ignore [missing-attribute]
                my_new_unit.optimizer.state_dict(),
                # pyrefly: ignore [missing-attribute]
                my_unit.optimizer.state_dict(),
            )
            assert_state_dict_eq(
                tc, my_new_unit.module.state_dict(), my_unit.module.state_dict()
            )
        finally:
            dist.barrier()  # avoid race condition
            if get_global_rank() == 0:
                shutil.rmtree(temp_dir)  # delete temp directory

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_save_default_planner_storage_components(
        self, mock_dist_cp: MagicMock
    ) -> None:
        from torch.distributed.checkpoint._fsspec_filesystem import FsspecWriter

        input_dim = 2
        save_every_n_train_steps = 1

        my_unit = DummyTrainUnit(input_dim=input_dim)
        state = get_dummy_train_state()

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=save_every_n_train_steps,
                knob_options=KnobOptions(1),
            )

            dcp_cb._checkpoint_impl(
                state=state,
                unit=my_unit,
                checkpoint_id=temp_dir,
                hook="on_train_epoch_end",
            )

            planner = mock_dist_cp.save.call_args_list[0][1]["planner"]
            storage_writer = mock_dist_cp.save.call_args_list[0][1]["storage_writer"]

            self.assertIsInstance(planner, DefaultSavePlanner)
            self.assertIsInstance(storage_writer, FsspecWriter)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_save_planner_storage_components(self, mock_dist_cp: MagicMock) -> None:
        input_dim = 2
        save_every_n_train_steps = 1

        my_unit = DummyTrainUnit(input_dim=input_dim)
        state = get_dummy_train_state()

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                save_every_n_train_steps=save_every_n_train_steps,
                knob_options=KnobOptions(1),
            )

            dcp_cb._checkpoint_impl(
                state=state,
                unit=my_unit,
                checkpoint_id=temp_dir,
                hook="on_train_epoch_end",
                planner=DummySavePlanner(),
                storage_writer=DummyStorageWriter(path=temp_dir),
            )

            planner = mock_dist_cp.save.call_args_list[0][1]["planner"]
            storage_writer = mock_dist_cp.save.call_args_list[0][1]["storage_writer"]

            self.assertIsInstance(planner, DummySavePlanner)
            self.assertIsInstance(storage_writer, DummyStorageWriter)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_async_checkpoint_process_group_is_used_only_for_async_saves(
        self, mock_dist_cp: MagicMock
    ) -> None:
        async_process_group = MagicMock(spec=dist.ProcessGroup)
        state = get_dummy_train_state()
        unit = DummyTrainUnit(input_dim=2)

        with tempfile.TemporaryDirectory() as temp_dir:
            for async_checkpoint, async_pg, expected_save, expected_pg in (
                (True, None, mock_dist_cp.async_save, None),
                (
                    True,
                    async_process_group,
                    mock_dist_cp.async_save,
                    async_process_group,
                ),
                (False, async_process_group, mock_dist_cp.save, None),
            ):
                with self.subTest(async_checkpoint=async_checkpoint, async_pg=async_pg):
                    mock_dist_cp.reset_mock()
                    dcp_cb = DistributedCheckpointSaver(
                        temp_dir,
                        async_checkpoint=async_checkpoint,
                        async_checkpoint_process_group=async_pg,
                    )
                    dcp_cb._checkpoint_impl(
                        state=state,
                        unit=unit,
                        checkpoint_id=temp_dir,
                        hook="on_train_epoch_end",
                    )

                    self.assertIs(
                        expected_save.call_args.kwargs["process_group"], expected_pg
                    )

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_restore_default_planner_storage_components(
        self, mock_dist_cp: MagicMock
    ) -> None:
        from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader

        my_unit = DummyTrainUnit(input_dim=2)
        restore_options = RestoreOptions(restore_optimizers=False)
        DistributedCheckpointSaver.restore(
            path="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
        )
        planner = mock_dist_cp.load.call_args[1]["planner"]
        storage_reader = mock_dist_cp.load.call_args[1]["storage_reader"]

        self.assertIsInstance(planner, DefaultLoadPlanner)
        self.assertIsInstance(storage_reader, FsspecReader)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_restore_with_id_default_planner_storage_components(
        self, mock_dist_cp: MagicMock
    ) -> None:
        from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader

        my_unit = DummyTrainUnit(input_dim=2)
        restore_options = RestoreOptions(restore_optimizers=False)
        DistributedCheckpointSaver.restore_with_id(
            checkpoint_id="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
        )
        planner = mock_dist_cp.load.call_args[1]["planner"]
        storage_reader = mock_dist_cp.load.call_args[1]["storage_reader"]

        self.assertIsInstance(planner, DefaultLoadPlanner)
        self.assertIsInstance(storage_reader, FsspecReader)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_restore_planner_storage_components(self, mock_dist_cp: MagicMock) -> None:
        my_unit = DummyTrainUnit(input_dim=2)
        restore_options = RestoreOptions(restore_optimizers=False)
        DistributedCheckpointSaver.restore(
            path="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
            planner=DummyLoadPlanner(),
            storage_reader=DummyStorageReader(path="path/to/snapshot"),
        )
        planner = mock_dist_cp.load.call_args[1]["planner"]
        storage_reader = mock_dist_cp.load.call_args[1]["storage_reader"]

        self.assertIsInstance(planner, DummyLoadPlanner)
        self.assertIsInstance(storage_reader, DummyStorageReader)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_restore_with_id_planner_storage_components(
        self, mock_dist_cp: MagicMock
    ) -> None:
        my_unit = DummyTrainUnit(input_dim=2)
        restore_options = RestoreOptions(restore_optimizers=False)
        DistributedCheckpointSaver.restore_with_id(
            checkpoint_id="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
            planner=DummyLoadPlanner(),
            storage_reader=DummyStorageReader(path="path/to/snapshot"),
        )
        planner = mock_dist_cp.load.call_args[1]["planner"]
        storage_reader = mock_dist_cp.load.call_args[1]["storage_reader"]

        self.assertIsInstance(planner, DummyLoadPlanner)
        self.assertIsInstance(storage_reader, DummyStorageReader)

    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_restore_allow_partial_loading(self, mock_dist_cp: MagicMock) -> None:
        my_unit = DummyTrainUnit(input_dim=2)
        restore_options = RestoreOptions(strict=False)
        DistributedCheckpointSaver.restore(
            path="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
        )

        allow_partial_load = mock_dist_cp.load.call_args[1][
            "planner"
        ].allow_partial_load
        self.assertTrue(allow_partial_load)

        restore_options = RestoreOptions(strict=True)
        DistributedCheckpointSaver.restore(
            path="path/to/snapshot",
            unit=my_unit,
            restore_options=restore_options,
        )

        allow_partial_load = mock_dist_cp.load.call_args[1][
            "planner"
        ].allow_partial_load
        self.assertFalse(allow_partial_load)

    @patch("torch.distributed.destroy_process_group")
    @patch("torchtnt.framework.callbacks.dcp_saver.dcp")
    def test_gloo_pg_restore(
        self, mock_dist_cp: MagicMock, mock_destroy_process_group: MagicMock
    ) -> None:
        my_unit = DummyAutoUnit(module=nn.Linear(2, 3))
        DistributedCheckpointSaver.restore(path="path/to/snapshot", unit=my_unit)
        process_group = mock_dist_cp.load.call_args.kwargs["process_group"]
        self.assertEqual(process_group, None)
        mock_destroy_process_group.assert_not_called()

    def test_save_restore_multi_optimizers(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2
        max_epochs = 1

        my_unit = DummyMultiOptimUnit(input_dim=input_dim)
        dataloader = generate_random_dataloader(dataset_len, input_dim, batch_size)
        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                knob_options=KnobOptions(1),
            )
            train(my_unit, dataloader, max_epochs=max_epochs, callbacks=[dcp_cb])

            my_unit_clone = DummyMultiOptimUnit(input_dim=input_dim)
            dcp_cb.restore_from_latest(temp_dir, my_unit_clone)

    def test_save_restore_predict(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2

        my_unit = DummyPredictUnit(input_dim=input_dim)

        # pyre-ignore[16]: Add new attribute for testing
        my_unit.output_mean = DummyMeanMetric()

        # pyre-ignore[16]: Add at least one element to the metric
        my_unit.output_mean.update(1.0)

        dataloader = generate_dummy_stateful_dataloader(
            dataset_len, input_dim, batch_size
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                knob_options=KnobOptions(1),
                save_every_n_predict_steps=2,
            )

            predict(my_unit, dataloader, callbacks=[dcp_cb])

            generated_ckpts = os.listdir(temp_dir)
            expected_ckpts = [
                "epoch_0_predict_step_2",
                "epoch_0_predict_step_4",
                "epoch_1_predict_step_5",
            ]

            self.assertCountEqual(generated_ckpts, expected_ckpts)

            latest_ckpt_path = none_throws(get_latest_checkpoint_path(temp_dir))
            self.assertEqual(
                latest_ckpt_path, os.path.join(temp_dir, expected_ckpts[-1])
            )

            expected_keys = [
                "predict_progress",
                "predict_dataloader",
                "output_mean",
            ]

            # Check keys on a checkpoint other than the latest since it won't have dataloader state
            ckpt_path = f"{temp_dir}/{expected_ckpts[0]}"

            storage_reader = FsspecReader(ckpt_path)
            metadata = storage_reader.read_metadata()
            self.assertCountEqual(
                # Get base keys after the app_state wrapper
                {key.split(".")[1] for key in metadata.state_dict_metadata.keys()},
                expected_keys,
            )

            # Now make sure that the same exact keys are used when restoring
            with patch("torchtnt.framework.callbacks.dcp_saver.dcp.load") as mock_load:
                DistributedCheckpointSaver.restore(
                    ckpt_path, my_unit, predict_dataloader=dataloader
                )
                self.assertCountEqual(
                    [*mock_load.call_args[0][0]["app_state"].state_dict().keys()],
                    expected_keys,
                )

            # Double check that the module parameters are not overwritten when loading cktp
            my_unit = DummyPredictUnit(input_dim=input_dim)
            my_unit.module.weight.data.fill_(0.0)
            my_unit.module.bias.data.fill_(1.0)

            DistributedCheckpointSaver.restore(
                ckpt_path, my_unit, predict_dataloader=dataloader
            )

            self.assertTrue(
                torch.allclose(
                    my_unit.module.weight.data, torch.zeros(input_dim, input_dim)
                )
            )
            self.assertTrue(
                torch.allclose(
                    my_unit.module.bias.data, torch.ones(input_dim, input_dim)
                )
            )

    def test_save_restore_evaluate(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2

        my_unit = DummyEvalUnit(input_dim=input_dim)
        my_unit.loss = 0.1  # pyre-ignore[16]: Add new attribute for testing

        dataloader = generate_dummy_stateful_dataloader(
            dataset_len, input_dim, batch_size
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                knob_options=KnobOptions(1),
                save_every_n_eval_steps=2,
                best_checkpoint_config=BestCheckpointConfig(monitored_metric="loss"),
            )

            evaluate(my_unit, dataloader, callbacks=[dcp_cb])

            # For pure evaluation, the metric value should not be included
            generated_ckpts = os.listdir(temp_dir)
            expected_ckpts = [
                "epoch_0_eval_step_2",
                "epoch_0_eval_step_4",
            ]

            self.assertCountEqual(generated_ckpts, expected_ckpts)

            ckpt_path = none_throws(get_latest_checkpoint_path(temp_dir))
            self.assertEqual(ckpt_path, os.path.join(temp_dir, expected_ckpts[-1]))

            expected_keys = [
                "eval_progress",
                "eval_dataloader",
            ]
            storage_reader = FsspecReader(ckpt_path)
            metadata = storage_reader.read_metadata()
            self.assertCountEqual(
                # Get base keys after the app_state wrapper
                {key.split(".")[1] for key in metadata.state_dict_metadata.keys()},
                expected_keys,
            )

            # Now make sure that the same exact keys are used when restoring
            with patch("torchtnt.framework.callbacks.dcp_saver.dcp.load") as mock_load:
                DistributedCheckpointSaver.restore(
                    ckpt_path, my_unit, eval_dataloader=dataloader
                )
                self.assertCountEqual(
                    [*mock_load.call_args[0][0]["app_state"].state_dict().keys()],
                    expected_keys,
                )

            # Double check that the module parameters are not overwritten when loading cktp
            my_unit = DummyEvalUnit(input_dim=input_dim)
            my_unit.module.weight.data.fill_(0.0)
            my_unit.module.bias.data.fill_(1.0)

            DistributedCheckpointSaver.restore(
                ckpt_path, my_unit, predict_dataloader=dataloader
            )

            self.assertTrue(
                torch.allclose(
                    my_unit.module.weight.data, torch.zeros(input_dim, input_dim)
                )
            )
            self.assertTrue(
                torch.allclose(
                    my_unit.module.bias.data, torch.ones(input_dim, input_dim)
                )
            )

    def test_save_restore_fit_eval_every_n_epochs(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2

        my_unit = DummyAutoUnit(module=nn.Linear(input_dim, 2))
        my_unit.output_mean = DummyMeanMetric()
        my_unit.loss = 0.1

        train_dataloader = generate_dummy_stateful_dataloader(
            dataset_len, input_dim, batch_size
        )

        eval_dataloader = generate_dummy_stateful_dataloader(
            dataset_len, input_dim, batch_size
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                knob_options=KnobOptions(1),
                save_every_n_train_steps=2,
                save_every_n_eval_steps=2,
                best_checkpoint_config=BestCheckpointConfig(monitored_metric="loss"),
            )

            fit(
                my_unit,
                max_epochs=1,
                train_dataloader=train_dataloader,
                eval_dataloader=eval_dataloader,
                evaluate_every_n_epochs=1,
                callbacks=[dcp_cb],
            )

            generated_ckpts = os.listdir(temp_dir)
            # Since we are using FIT, the metric value should be included
            expected_ckpts_to_dl_mapping: Dict[str, Optional[str]] = {
                "epoch_0_train_step_2_eval_step_0_loss=0.1": "train_dataloader",
                "epoch_0_train_step_4_eval_step_0_loss=0.1": "train_dataloader",
                "epoch_1_train_step_5_eval_step_2_loss=0.1": "eval_dataloader",
                "epoch_1_train_step_5_eval_step_4_loss=0.1": "eval_dataloader",
                "epoch_1_train_step_5_eval_step_5_loss=0.1": None,
            }
            self.assertCountEqual(
                generated_ckpts, [*expected_ckpts_to_dl_mapping.keys()]
            )

            expected_keys = [
                "module",  # Both train and eval checkpoints save full app_state in fit
                "optimizer",
                "lr_scheduler",
                "train_progress",
                "eval_progress",
                "predict_progress",  # included because of AutoUnit
                "test_progress",  # included because of AutoUnit
                "output_mean",
            ]

            for ckpt_path, dl_key in expected_ckpts_to_dl_mapping.items():
                full_ckpt_path = os.path.join(temp_dir, ckpt_path)
                expected_keys_with_dl = list(expected_keys)
                if dl_key:
                    expected_keys_with_dl.append(dl_key)

                storage_reader = FsspecReader(full_ckpt_path)
                metadata = storage_reader.read_metadata()
                self.assertCountEqual(
                    # Get base keys after the app_state wrapper
                    {key.split(".")[1] for key in metadata.state_dict_metadata.keys()},
                    expected_keys_with_dl,
                )

                # Now make sure that the same exact keys are used when restoring
                with patch(
                    "torchtnt.framework.callbacks.dcp_saver.dcp.load"
                ) as mock_load:
                    DistributedCheckpointSaver.restore(
                        full_ckpt_path,
                        my_unit,
                        train_dataloader=train_dataloader,
                        eval_dataloader=eval_dataloader,
                    )
                    self.assertCountEqual(
                        [*mock_load.call_args[0][0]["app_state"].state_dict().keys()],
                        expected_keys_with_dl,
                    )

    def test_save_restore_fit_save_every_n_eval_epochs(self) -> None:
        input_dim = 2
        dataset_len = 10
        batch_size = 2

        my_unit = DummyAutoUnit(module=nn.Linear(input_dim, 2))
        my_unit.output_mean = DummyMeanMetric()
        my_unit.loss = 0.1

        train_dataloader = generate_dummy_stateful_dataloader(
            dataset_len, input_dim, batch_size
        )

        eval_dataloader = generate_dummy_stateful_dataloader(
            dataset_len, input_dim, batch_size
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                knob_options=KnobOptions(1),
                save_every_n_eval_epochs=1,
                best_checkpoint_config=BestCheckpointConfig(monitored_metric="loss"),
            )

            fit(
                my_unit,
                max_epochs=1,
                evaluate_every_n_steps=1,
                train_dataloader=train_dataloader,
                eval_dataloader=eval_dataloader,
                callbacks=[dcp_cb],
            )

            generated_ckpts = os.listdir(temp_dir)
            # fbvscode.set_trace()
            # Since we are using FIT, the metric value should be included
            expected_ckpts_to_dl_mapping = {
                "epoch_0_train_step_1_eval_step_5_loss=0.1",
                "epoch_0_train_step_2_eval_step_10_loss=0.1",
                "epoch_0_train_step_3_eval_step_15_loss=0.1",
                "epoch_0_train_step_4_eval_step_20_loss=0.1",
                "epoch_0_train_step_5_eval_step_25_loss=0.1",
                "epoch_1_train_step_5_eval_step_30_loss=0.1",
            }
            self.assertCountEqual(generated_ckpts, [*expected_ckpts_to_dl_mapping])

            expected_keys = [
                "module",  # Both train and eval checkpoints save full app_state in fit
                "optimizer",
                "lr_scheduler",
                "train_progress",
                "eval_progress",
                "predict_progress",  # included because of AutoUnit
                "test_progress",  # included because of AutoUnit
                "output_mean",
                "eval_dataloader",
                "train_dataloader",
            ]

            for ckpt_path in expected_ckpts_to_dl_mapping:
                full_ckpt_path = os.path.join(temp_dir, ckpt_path)
                expected_keys_with_dl = list(expected_keys)
                storage_reader = FsspecReader(full_ckpt_path)
                metadata = storage_reader.read_metadata()
                if ckpt_path == "epoch_1_train_step_5_eval_step_30_loss=0.1":
                    # remove dataloader keys as final checkpoint wont have them
                    expected_keys_with_dl = expected_keys_with_dl[:-1]
                appstate_keys = {
                    key.split(".")[1] for key in metadata.state_dict_metadata.keys()
                }
                self.assertCountEqual(
                    # Get base keys after the app_state wrapper
                    appstate_keys,
                    expected_keys_with_dl,
                    msg=f"key: {ckpt_path}, {expected_keys_with_dl=}, {appstate_keys=},",
                )

                # Now make sure that the same exact keys are used when restoring
                with patch(
                    "torchtnt.framework.callbacks.dcp_saver.dcp.load"
                ) as mock_load:
                    DistributedCheckpointSaver.restore(
                        full_ckpt_path,
                        my_unit,
                        train_dataloader=train_dataloader,
                        eval_dataloader=eval_dataloader,
                    )
                    self.assertCountEqual(
                        [*mock_load.call_args[0][0]["app_state"].state_dict().keys()],
                        expected_keys_with_dl,
                    )

    def test_save_fit_eval_every_n_steps(self) -> None:
        input_dim = 2

        my_unit = DummyAutoUnit(module=nn.Linear(input_dim, 2))
        my_unit.output_mean = DummyMeanMetric()

        train_dataloader = generate_dummy_stateful_dataloader(10, input_dim, 2)
        eval_dataloader = generate_dummy_stateful_dataloader(8, input_dim, 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            dcp_cb = DistributedCheckpointSaver(
                temp_dir,
                knob_options=KnobOptions(1),
                save_every_n_train_steps=2,
                save_every_n_eval_steps=2,
            )

            fit(
                my_unit,
                max_epochs=1,
                train_dataloader=train_dataloader,
                eval_dataloader=eval_dataloader,
                evaluate_every_n_steps=2,
                evaluate_every_n_epochs=None,
                callbacks=[dcp_cb],
            )

            generated_ckpts = os.listdir(temp_dir)
            expected_ckpts_to_dl_mapping: Dict[str, Tuple[str, ...]] = {
                # First train 2 steps
                "epoch_0_train_step_2_eval_step_0": ("train_dataloader",),
                # Then do a whole evaluation (4 steps)
                "epoch_0_train_step_2_eval_step_2": (
                    "train_dataloader",
                    "eval_dataloader",
                ),
                "epoch_0_train_step_2_eval_step_4": (
                    "train_dataloader",
                    "eval_dataloader",
                ),
                # Then train other two steps
                "epoch_0_train_step_4_eval_step_4": ("train_dataloader",),
                # Finally do a whole evaluation (4 steps)
                "epoch_0_train_step_4_eval_step_6": (
                    "train_dataloader",
                    "eval_dataloader",
                ),
                "epoch_0_train_step_4_eval_step_8": (
                    "train_dataloader",
                    "eval_dataloader",
                ),
                # Last checkpoint (on_train_end)
                "epoch_1_train_step_5_eval_step_8": (),
            }
            self.assertCountEqual(
                generated_ckpts, [*expected_ckpts_to_dl_mapping.keys()]
            )

            expected_keys = [
                "module",  # Both train and eval checkpoints save full app_state in fit
                "optimizer",
                "lr_scheduler",
                "train_progress",
                "eval_progress",
                "predict_progress",  # included because of AutoUnit
                "test_progress",  # included because of AutoUnit
                "output_mean",
            ]

            for ckpt_path, expected_dls in expected_ckpts_to_dl_mapping.items():
                expected_keys_with_dls = [*expected_keys, *expected_dls]
                full_ckpt_path = os.path.join(temp_dir, ckpt_path)
                storage_reader = FsspecReader(full_ckpt_path)
                metadata = storage_reader.read_metadata()
                self.assertCountEqual(
                    # Get base keys after the app_state wrapper
                    {key.split(".")[1] for key in metadata.state_dict_metadata.keys()},
                    expected_keys_with_dls,
                )

                # Now make sure that the same exact keys are used when restoring
                with patch(
                    "torchtnt.framework.callbacks.dcp_saver.dcp.load"
                ) as mock_load:
                    DistributedCheckpointSaver.restore(
                        full_ckpt_path,
                        my_unit,
                        train_dataloader=train_dataloader,
                        eval_dataloader=eval_dataloader,
                    )
                    self.assertCountEqual(
                        [*mock_load.call_args[0][0]["app_state"].state_dict().keys()],
                        expected_keys_with_dls,
                    )

    def test_maybe_add_dataloader_per_rank_metadata_fallback(self) -> None:
        # For per-rank checkpoints (saved without a dir-level manifest), the global
        # read_metadata() raises. _maybe_add_dataloader_to_app_state should fall back
        # to the rank-local read_metadata(rank=...), mirroring dcp's _load_state_dict.
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        rank_metadata = Metadata(
            state_dict_metadata={f"app_state.{train_dl_key}": MagicMock()}
        )

        storage_reader = MagicMock(spec=PerRankAwareStorageReader)
        storage_reader.read_metadata.side_effect = lambda *args, **kwargs: (
            rank_metadata if "rank" in kwargs else _raise_no_global_metadata()
        )

        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2)
        )

        app_state = DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
            app_state={},
            checkpoint_path=None,
            storage_reader=storage_reader,
            train_dataloader=stateful_dataloader,
        )

        # The global read failed, so the per-rank read must have been called with rank=.
        rank_calls = [
            call
            for call in storage_reader.read_metadata.call_args_list
            if "rank" in call.kwargs
        ]
        self.assertEqual(len(rank_calls), 1)
        self.assertEqual(rank_calls[0].kwargs["rank"], get_global_rank())

        # The dataloader from the rank-local metadata is added to the app state.
        self.assertIn(train_dl_key, app_state)
        self.assertIs(app_state[train_dl_key], stateful_dataloader)

    @patch("torchtnt.framework.callbacks.dcp_saver.get_world_size", return_value=4)
    @patch("torchtnt.framework.callbacks.dcp_saver.get_global_rank", return_value=2)
    def test_rank_local_state_uses_versioned_dcp_native_payload(
        self,
        _mock_global_rank: MagicMock,
        _mock_world_size: MagicMock,
    ) -> None:
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2), some_data=9
        )

        state = _RankLocalStateful(stateful_dataloader).state_dict()

        self.assertEqual(
            state["__torchtnt_rank_2_of_4"],
            {
                "format_version": 1,
                "world_size": 4,
                "state": stateful_dataloader.state_dict(),
            },
        )

    @patch("torchtnt.framework.callbacks.dcp_saver.get_world_size", return_value=2)
    def test_maybe_add_dataloader_prefers_complete_rank_local_format(
        self, _mock_world_size: MagicMock
    ) -> None:
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        storage_reader = MagicMock(spec=FileSystemReader)
        storage_reader.read_metadata.return_value = Metadata(
            state_dict_metadata={
                f"app_state.{train_dl_key}.__torchtnt_rank_0_of_2": MagicMock(),
                f"app_state.{train_dl_key}.__torchtnt_rank_1_of_2": MagicMock(),
            }
        )
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2), some_data=-1
        )

        app_state = DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
            app_state={},
            checkpoint_path=None,
            storage_reader=storage_reader,
            train_dataloader=stateful_dataloader,
        )

        rank_local_stateful = app_state[train_dl_key]
        self.assertIsInstance(rank_local_stateful, _RankLocalStateful)
        rank_local_stateful.load_state_dict(
            {
                "__torchtnt_rank_0_of_2": {
                    "format_version": 1,
                    "world_size": 2,
                    "state": {"some_data": 7},
                }
            }
        )
        self.assertEqual(stateful_dataloader.some_data, 7)

    @patch("torchtnt.framework.callbacks.dcp_saver.get_world_size", return_value=2)
    def test_maybe_add_dataloader_strict_rejects_different_world_size(
        self, _mock_world_size: MagicMock
    ) -> None:
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        storage_reader = MagicMock(spec=FileSystemReader)
        storage_reader.read_metadata.return_value = Metadata(
            state_dict_metadata={
                f"app_state.{train_dl_key}.__torchtnt_rank_{rank}_of_4": MagicMock()
                for rank in range(4)
            }
        )
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2)
        )

        with self.assertRaisesRegex(RuntimeError, "different world size"):
            DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
                app_state={},
                checkpoint_path=None,
                storage_reader=storage_reader,
                train_dataloader=stateful_dataloader,
            )

    @patch("torchtnt.framework.callbacks.dcp_saver.get_world_size", return_value=2)
    def test_maybe_add_dataloader_rank_zero_fallback_for_different_world_size(
        self, _mock_world_size: MagicMock
    ) -> None:
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        storage_reader = MagicMock(spec=FileSystemReader)
        storage_reader.read_metadata.return_value = Metadata(
            state_dict_metadata={
                f"app_state.{train_dl_key}.__torchtnt_rank_{rank}_of_4": MagicMock()
                for rank in range(4)
            }
        )
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2), some_data=-1
        )

        app_state = DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
            app_state={},
            checkpoint_path=None,
            storage_reader=storage_reader,
            train_dataloader=stateful_dataloader,
            dataloader_topology_restore_mode=(
                DataloaderTopologyRestoreMode.RANK_ZERO_FALLBACK
            ),
        )

        rank_local_stateful = app_state[train_dl_key]
        self.assertIsInstance(rank_local_stateful, _RankLocalStateful)
        self.assertEqual(
            rank_local_stateful.state_dict().keys(), {"__torchtnt_rank_0_of_4"}
        )
        rank_local_stateful.load_state_dict(
            {
                "__torchtnt_rank_0_of_4": {
                    "format_version": 1,
                    "world_size": 4,
                    "state": {"some_data": 11},
                }
            }
        )
        self.assertEqual(stateful_dataloader.some_data, 11)

    @patch("torchtnt.framework.callbacks.dcp_saver.get_world_size", return_value=2)
    def test_maybe_add_dataloader_rejects_incomplete_rank_local_format(
        self, _mock_world_size: MagicMock
    ) -> None:
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        storage_reader = MagicMock(spec=FileSystemReader)
        storage_reader.read_metadata.return_value = Metadata(
            state_dict_metadata={
                f"app_state.{train_dl_key}.__torchtnt_rank_0_of_3": MagicMock(),
                f"app_state.{train_dl_key}.__torchtnt_rank_2_of_3": MagicMock(),
            }
        )
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2)
        )

        with self.assertRaisesRegex(RuntimeError, "contiguous entry"):
            DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
                app_state={},
                checkpoint_path=None,
                storage_reader=storage_reader,
                train_dataloader=stateful_dataloader,
                dataloader_topology_restore_mode=(
                    DataloaderTopologyRestoreMode.RANK_ZERO_FALLBACK
                ),
            )

    @patch("torchtnt.framework.callbacks.dcp_saver.get_world_size", return_value=3)
    def test_maybe_add_dataloader_rejects_missing_trailing_rank(
        self, _mock_world_size: MagicMock
    ) -> None:
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        storage_reader = MagicMock(spec=FileSystemReader)
        storage_reader.read_metadata.return_value = Metadata(
            state_dict_metadata={
                f"app_state.{train_dl_key}.__torchtnt_rank_{rank}_of_4": MagicMock()
                for rank in range(3)
            }
        )
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2)
        )

        with self.assertRaisesRegex(RuntimeError, "contiguous entry"):
            DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
                app_state={},
                checkpoint_path=None,
                storage_reader=storage_reader,
                train_dataloader=stateful_dataloader,
                dataloader_topology_restore_mode=(
                    DataloaderTopologyRestoreMode.RANK_ZERO_FALLBACK
                ),
            )

    def test_maybe_add_dataloader_falls_back_to_legacy_format(self) -> None:
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        storage_reader = MagicMock(spec=FileSystemReader)
        storage_reader.read_metadata.return_value = Metadata(
            state_dict_metadata={
                f"app_state.{train_dl_key}.some_data": MagicMock(),
            }
        )
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2)
        )

        app_state = DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
            app_state={},
            checkpoint_path=None,
            storage_reader=storage_reader,
            train_dataloader=stateful_dataloader,
        )

        self.assertIs(app_state[train_dl_key], stateful_dataloader)

    def test_maybe_add_dataloader_does_not_match_unrelated_metadata(self) -> None:
        train_dl_key = _PHASE_DL_STATE_KEY_MAPPING[Phase.TRAIN]
        storage_reader = MagicMock(spec=FileSystemReader)
        storage_reader.read_metadata.return_value = Metadata(
            state_dict_metadata={
                f"unrelated_{train_dl_key}_backup.some_data": MagicMock()
            }
        )
        stateful_dataloader = DummyStatefulDataLoader(
            dataloader=generate_random_dataloader(10, 2, 2)
        )

        app_state = DistributedCheckpointSaver._maybe_add_dataloader_to_app_state(
            app_state={},
            checkpoint_path=None,
            storage_reader=storage_reader,
            train_dataloader=stateful_dataloader,
        )

        self.assertNotIn(train_dl_key, app_state)


def _raise_no_global_metadata() -> Metadata:
    raise AssertionError("Unknown module type rank_0")


class PerRankAwareStorageReader:
    """Reader whose read_metadata accepts a ``rank`` kwarg, so the per-rank fallback guard
    (``"kwargs" in inspect.signature(...).parameters``) is satisfied during testing."""

    def read_metadata(self, **kwargs: Any) -> Metadata:
        raise NotImplementedError


class LazyResumeDataLoader:
    """Stateful loader whose restored position takes effect on the first batch."""

    def __init__(self, num_batches: int) -> None:
        self.num_batches = num_batches
        self.position = 0
        self.batches_per_epoch: List[int] = []
        self._pending_position: Optional[int] = None

    def state_dict(self) -> Dict[str, Any]:
        return {"position": self.position}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._pending_position = state_dict["position"]

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        self.position = 0
        self.batches_per_epoch.append(0)
        while True:
            if self._pending_position is not None:
                self.position = self._pending_position
                self._pending_position = None
            if self.position >= self.num_batches:
                return
            self.position += 1
            self.batches_per_epoch[-1] += 1
            yield torch.rand(1, 2), torch.zeros(1, dtype=torch.long)


class DummyStatefulDataLoader:
    def __init__(self, dataloader: DataLoader, some_data: int = 1) -> None:
        self.dataloader = dataloader
        self.some_data = some_data
        self.state_dict_call_count = 0
        self.load_state_dict_call_count = 0

    def state_dict(self) -> Dict[str, Any]:
        self.state_dict_call_count += 1
        return {"some_data": self.some_data}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.load_state_dict_call_count += 1
        self.some_data = state_dict["some_data"]

    def __iter__(self) -> Iterator[object]:
        return iter(self.dataloader)


class DummySavePlanner(DefaultSavePlanner):
    def __init__(self) -> None:
        super().__init__()

    # pyrefly: ignore [bad-override]
    def set_up_planner(
        self,
        state_dict: STATE_DICT_TYPE,
        storage_meta: Optional[StorageMeta],
        is_coordinator: bool,
    ) -> None:
        super().set_up_planner(state_dict, storage_meta, is_coordinator)


class DummyLoadPlanner(DefaultLoadPlanner):
    def __init__(self) -> None:
        super().__init__()

    # pyrefly: ignore [bad-override]
    def set_up_planner(
        self,
        state_dict: STATE_DICT_TYPE,
        metadata: Optional[Metadata],
        is_coordinator: bool,
    ) -> None:
        super().set_up_planner(state_dict, metadata, is_coordinator)


class DummyStorageWriter(FileSystemWriter):
    def __init__(self, path: str) -> None:
        super().__init__(path)

    def set_up_storage_writer(
        self, is_coordinator: bool, *args: Any, **kwargs: Any
    ) -> None:
        pass


class DummyStorageReader(FileSystemReader):
    def __init__(self, path: str) -> None:
        super().__init__(path)

    # pyrefly: ignore [bad-override-param-name]
    def set_up_storage_reader(
        self, is_coordinator: bool, *args: Any, **kwargs: Any
    ) -> None:
        pass

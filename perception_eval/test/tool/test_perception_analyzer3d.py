# Copyright 2022 TIER IV, Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# import os.path as osp
# import tempfile
# from typing import List
# from typing import Union

# from perception_eval.tool import PerceptionAnalyzer3D
# from perception_eval.tool import PlotAxes
# import pytest

# @pytest.mark.skip(reason="pickle data is deprecated.")
# class TestPerceptionAnalyzer3D:
#     data_dir: str = osp.join(osp.dirname(__file__), "../sample_data")
#     tmpdir = tempfile.TemporaryDirectory()
#     analyzer = PerceptionAnalyzer3D.from_scenario(
#         tmpdir.name,
#         osp.join(data_dir, "scenario.yaml"),
#     )
#     analyzer.add_from_pkl(osp.join(data_dir, "pkl/sample_result.pkl"))
#     uuid: str = "dcb2b352232fff50c4fad23718f31611"

#     def test_analyze(self):
#         """[summary]
#         Test PerceptionAnalyzer3D.analyze().
#         """
#         self.analyzer.analyze()

#     def test_summarize_ratio(self):
#         """[summary]
#         Test PerceptionAnalyzer3D.summarize_ratio().
#         """
#         self.analyzer.summarize_ratio()

#     def test_summarize_score(self):
#         """[summary]
#         Test PerceptionAnalyzer3D.summarize_score().
#         """
#         self.analyzer.summarize_score()

#     def test_summarize_error(self):
#         """[summary]
#         Test PerceptionAnalyzer3D.summarize_error().
#         """
#         self.analyzer.summarize_error()

#     @pytest.mark.parametrize("columns", (["x", "y"], "yaw", ["w", "l"], ["vx", "vy"]))
#     def test_plot_state(self, columns: Union[str, List[str]]):
#         """[summary]
#         Test to plot state for each columns.
#         """
#         for mode in PlotAxes:
#             self.analyzer.plot_state(
#                 uuid=self.uuid,
#                 columns=columns,
#                 mode=mode,
#             )

#     @pytest.mark.parametrize("columns", (["x", "y"], "yaw", ["w", "l"], ["vx", "vy"]))
#     def test_plot_error(self, columns: Union[str, List[str]]):
#         """[summary]
#         Test to plot error for each column.
#         """
#         for mode in PlotAxes:
#             for heatmap in (False, True):
#                 self.analyzer.plot_error(
#                     columns=columns,
#                     mode=mode,
#                     heatmap=heatmap,
#                 )

#     def test_plot_num_object(self):
#         """[summary]
#         Test to plot number of objects.
#         """
#         for mode in PlotAxes:
#             self.analyzer.plot_num_object(mode=mode)

#     @pytest.mark.parametrize("columns", (["x", "y"], "yaw", ["w", "l"], ["vx", "vy"]))
#     def test_box_plot(self, columns: Union[str, List[str]]):
#         """[summary]
#         Test to box plot for each column.
#         """
#         self.analyzer.box_plot(columns)

import tempfile
from test.util.dummy_object import make_dummy_data
import unittest

from perception_eval.common.dataset import FrameGroundTruth
from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import Label
from perception_eval.common.schema import FrameID
from perception_eval.common.transform import HomogeneousMatrix
from perception_eval.config import PerceptionEvaluationConfig
from perception_eval.evaluation.result.perception_frame_config import CriticalObjectFilterConfig
from perception_eval.evaluation.result.perception_frame_config import PerceptionPassFailConfig
from perception_eval.manager import PerceptionEvaluationManager
from perception_eval.tool import PerceptionAnalyzer3D
from perception_eval.util.debug import get_objects_with_difference
from pyquaternion import Quaternion


class TestPerceptionAnalyzer3DRatio(unittest.TestCase):
    target_labels = ["car", "bicycle", "pedestrian", "motorbike"]

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _analyze(self, matching_class_agnostic_fps: bool) -> PerceptionAnalyzer3D:
        """Evaluate one frame in which the pedestrian is detected on the spot but labeled as car."""
        config = PerceptionEvaluationConfig(
            dataset_paths=[self.tmpdir.name],
            frame_id="base_link",
            result_root_directory=self.tmpdir.name,
            evaluation_config_dict={
                "evaluation_task": "detection",
                "target_labels": self.target_labels,
                "max_x_position": 100.0,
                "max_y_position": 100.0,
                "center_distance_thresholds": [[1.0, 1.0, 1.0, 1.0]],
                "plane_distance_thresholds": [[1.0, 1.0, 1.0, 1.0]],
                "min_point_numbers": [0, 0, 0, 0],
                "label_prefix": "autoware",
                "matching_class_agnostic_fps": matching_class_agnostic_fps,
            },
            load_raw_data=False,
        )
        manager = PerceptionEvaluationManager(config, load_ground_truth=False)
        _, ground_truth_objects = make_dummy_data()
        estimated_objects = get_objects_with_difference(ground_truth_objects, (0.0, 0.0, 0.0), 0.0)
        estimated_objects[2].semantic_label = Label(AutowareLabel.CAR, "car", [])
        ego2map = HomogeneousMatrix((0.0, 0.0, 0.0), Quaternion(), src=FrameID.BASE_LINK, dst=FrameID.MAP)
        frame_ground_truth = FrameGroundTruth(
            unix_time=100, frame_name="0", objects=ground_truth_objects, transforms=[ego2map]
        )
        manager.add_frame_result(
            100,
            frame_ground_truth,
            estimated_objects,
            CriticalObjectFilterConfig(
                evaluator_config=config,
                target_labels=self.target_labels,
                max_x_position_list=[100.0] * 4,
                max_y_position_list=[100.0] * 4,
            ),
            PerceptionPassFailConfig(
                evaluator_config=config, target_labels=self.target_labels, matching_threshold_list=[1.0] * 4
            ),
        )
        analyzer = PerceptionAnalyzer3D(config)
        analyzer.add(manager.frame_results)
        return analyzer

    def test_ground_truth_of_fp_pair_is_counted_once(self):
        """A GT paired with a FP estimation is also listed as FN, it must be counted as one GT."""
        for matching_class_agnostic_fps in (False, True):
            with self.subTest(matching_class_agnostic_fps=matching_class_agnostic_fps):
                analyzer = self._analyze(matching_class_agnostic_fps)
                self.assertEqual(analyzer.num_tp, 3)
                self.assertEqual(analyzer.num_fp, 1)
                self.assertEqual(analyzer.num_fn, 1)
                self.assertEqual(analyzer.num_ground_truth, 4)
                self.assertEqual(analyzer.get_num_ground_truth(label="pedestrian"), 1)

                ratio = analyzer.summarize_ratio()
                self.assertAlmostEqual(ratio.loc["ALL", "TP"], 0.75)
                self.assertAlmostEqual(ratio.loc["ALL", "FN"], 0.25)
                self.assertAlmostEqual(ratio.loc["pedestrian", "FN"], 1.0)

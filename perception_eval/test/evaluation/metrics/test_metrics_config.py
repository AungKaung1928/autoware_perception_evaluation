# Copyright 2026 TIER IV, Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import TrafficLightLabel
from perception_eval.evaluation.metrics.config.classification_metrics_config import ClassificationMetricsConfig
from perception_eval.evaluation.metrics.config.tracking_metrics_config import TrackingMetricsConfig


class TestMetricsConfigSerialization(unittest.TestCase):
    def test_tracking_config_round_trip(self):
        """Test if `TrackingMetricsConfig` is restored from its own serialization."""
        config = TrackingMetricsConfig(
            target_labels=[AutowareLabel.CAR, AutowareLabel.PEDESTRIAN],
            center_distance_thresholds=[[1.0, 0.5]],
            center_distance_bev_thresholds=[[1.0, 0.5]],
            plane_distance_thresholds=[[2.0, 1.0]],
            iou_2d_thresholds=[[0.5, 0.3]],
            iou_3d_thresholds=[[0.5, 0.3]],
        )

        restored = TrackingMetricsConfig.deserialization(config.serialization())

        self.assertIsInstance(restored, TrackingMetricsConfig)
        self.assertEqual(restored.target_labels, config.target_labels)
        self.assertEqual(restored.center_distance_thresholds, config.center_distance_thresholds)
        self.assertEqual(restored.center_distance_bev_thresholds, config.center_distance_bev_thresholds)
        self.assertEqual(restored.plane_distance_thresholds, config.plane_distance_thresholds)
        self.assertEqual(restored.iou_2d_thresholds, config.iou_2d_thresholds)
        self.assertEqual(restored.iou_3d_thresholds, config.iou_3d_thresholds)

    def test_classification_config_round_trip(self):
        """Test if `ClassificationMetricsConfig` is restored for each label type."""
        patterns = [
            [AutowareLabel.CAR, AutowareLabel.BICYCLE],
            [TrafficLightLabel.GREEN, TrafficLightLabel.RED],
        ]
        for target_labels in patterns:
            with self.subTest(f"Test round trip with {type(target_labels[0]).__name__}"):
                config = ClassificationMetricsConfig(target_labels=target_labels)

                restored = ClassificationMetricsConfig.deserialization(config.serialization())

                self.assertIsInstance(restored, ClassificationMetricsConfig)
                self.assertEqual(restored.target_labels, target_labels)


if __name__ == "__main__":
    unittest.main()

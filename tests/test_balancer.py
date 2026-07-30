from src.edge_balancer.load_dispatcher import LoadDispatcher, ProcessingDestination
from src.edge_balancer.visual_complexity import VisualComplexityCalculator
import numpy as np


def test_dispatcher_offload_on_high_complexity():
    dispatcher = LoadDispatcher(complexity_threshold_offload=0.5)
    destination = dispatcher.decide_destination(c_vis=0.8)
    assert destination == ProcessingDestination.FOG_OFFLOAD


def test_dispatcher_drops_on_backpressure():
    dispatcher = LoadDispatcher(queue_max_size=2, backpressure_watermark=0.5)
    dispatcher.enqueue("item1", priority=1.0)
    destination = dispatcher.decide_destination(c_vis=0.1)
    assert destination == ProcessingDestination.DROP


def test_visual_complexity_zero_persons():
    calc = VisualComplexityCalculator()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = calc.compute(frame, [])
    assert result.n_pers == 0
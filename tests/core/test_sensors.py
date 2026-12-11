"""Unit tests for egocentric sensor interfaces and data contracts (M2.1)."""

import pytest

from roventra.core.sensors import RangeBeam, RangeScan, RangeSensor


def test_range_beam_valid() -> None:
    """RangeBeam should store relative angle, distance, and hit flag."""
    beam = RangeBeam(angle_offset=0.25, distance=1.8, hit=True)
    assert beam.angle_offset == pytest.approx(0.25)
    assert beam.distance == pytest.approx(1.8)
    assert beam.hit is True


def test_range_beam_rejects_negative_distance() -> None:
    """RangeBeam should reject negative distances."""
    with pytest.raises(ValueError, match="distance"):
        RangeBeam(angle_offset=0.0, distance=-0.1, hit=False)


def test_range_scan_properties() -> None:
    """RangeScan should compute num_beams, hit_beams, and min_distance."""
    beams = (
        RangeBeam(angle_offset=-0.5, distance=4.0, hit=False),
        RangeBeam(angle_offset=0.0, distance=1.2, hit=True),
        RangeBeam(angle_offset=0.5, distance=2.5, hit=True),
    )
    scan = RangeScan(beams=beams, max_range=4.0, timestamp=1.5)

    assert scan.num_beams == 3
    assert len(scan.hit_beams) == 2
    assert scan.min_distance == pytest.approx(1.2)
    assert scan.timestamp == pytest.approx(1.5)


def test_range_scan_empty_min_distance_is_none() -> None:
    """An empty RangeScan should return min_distance=None."""
    scan = RangeScan(beams=(), max_range=4.0)
    assert scan.num_beams == 0
    assert scan.min_distance is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_range": 0.0}, "max_range"),
        ({"max_range": 4.0, "timestamp": -0.5}, "timestamp"),
    ],
)

def test_range_scan_rejects_invalid_max_range_or_timestamp(
    kwargs: dict[str, float], match: str
) -> None:
    """RangeScan should reject non-positive max_range or negative timestamp."""
    with pytest.raises(ValueError, match=match):
        RangeScan(beams=(), **kwargs)  # type: ignore[arg-type]


def test_range_scan_rejects_beam_exceeding_max_range() -> None:
    """RangeScan should reject a beam whose distance exceeds max_range."""
    bad_beam = RangeBeam(angle_offset=0.0, distance=5.0, hit=True)
    with pytest.raises(ValueError, match="exceeds max_range"):
        RangeScan(beams=(bad_beam,), max_range=4.0)


def test_range_sensor_is_abstract() -> None:
    """RangeSensor cannot be instantiated directly."""
    with pytest.raises(TypeError):
        RangeSensor()  # type: ignore[abstract]


def test_range_sensor_subclass_contract() -> None:
    """A concrete RangeSensor subclass should produce a valid RangeScan."""

    class DummySensor(RangeSensor):
        @property
        def max_range(self) -> float:
            return 3.0

        @property
        def beam_angles(self) -> tuple[float, ...]:
            return (0.0,)

        def sense(self, timestamp: float = 0.0) -> RangeScan:
            return RangeScan(
                beams=(RangeBeam(angle_offset=0.0, distance=1.5, hit=True),),
                max_range=self.max_range,
                timestamp=timestamp,
            )

    sensor = DummySensor()
    scan = sensor.sense(timestamp=2.0)
    assert sensor.max_range == pytest.approx(3.0)
    assert sensor.beam_angles == (0.0,)
    assert scan.min_distance == pytest.approx(1.5)
    assert scan.timestamp == pytest.approx(2.0)
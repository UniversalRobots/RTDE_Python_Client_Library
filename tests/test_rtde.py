"""Offline tests for the RTDE client, run against tests/fake_controller.py."""

import os
import time

import pytest

import rtde
import rtde.rtde_config as rtde_config
from rtde.rtde_decode import decode_property

from fake_controller import FakeController

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "examples")

# One output variable per wire type the client decodes.
ALL_TYPES_OUTPUTS = [
    ("timestamp", "DOUBLE", 12.5),
    ("actual_q", "VECTOR6D", [0.0, -1.5, 1.25, -0.5, 1.5, 3.0]),
    ("actual_tool_accelerometer", "VECTOR3D", [0.25, -9.75, 0.5]),
    ("robot_mode", "INT32", -1),
    ("joint_mode", "VECTOR6INT32", [253, 255, -1, 0, 1, 2]),
    ("robot_status_bits", "UINT32", 0xFFFFFFFF),
    ("actual_digital_input_bits", "UINT64", 2**64 - 1),
    ("safety_mode", "UINT8", 255),
    ("output_bit_register_64", "BOOL", True),
    ("output_uint32_vector", "VECTOR6UINT32", [0, 1, 2, 3, 4, 0xFFFFFFFF]),
]

INPUTS = [
    ("input_double_register_0", "DOUBLE", 0.125),
    ("input_int_register_0", "INT32", -42),
    ("input_bit_registers0_to_31", "UINT32", 0x80000001),
    ("standard_digital_output_mask", "UINT8", 0x0F),
    ("input_bit_register_64", "BOOL", True),
]

VARIABLE_TYPES = dict(
    (name, data_type) for name, data_type, _ in ALL_TYPES_OUTPUTS + INPUTS
)


def sample_value(data_type, index):
    """Return a distinct, exactly representable value of ``data_type``."""
    scalars = {
        "DOUBLE": index + 0.5,
        "INT32": -index,
        "UINT32": index,
        "UINT64": 2**40 + index,
        "UINT8": index % 256,
        "BOOL": index % 2 == 1,
    }
    if data_type in scalars:
        return scalars[data_type]
    if data_type == "VECTOR3D":
        return [index + 0.25 * k for k in range(3)]
    if data_type == "VECTOR6D":
        return [index + 0.25 * k for k in range(6)]
    if data_type == "VECTOR6INT32":
        return [index - k for k in range(6)]
    return [index + k for k in range(6)]  # VECTOR6UINT32


@pytest.fixture
def controller():
    with FakeController(VARIABLE_TYPES) as fake:
        yield fake


@pytest.fixture
def con(controller):
    client = rtde.RTDE("127.0.0.1", controller.port)
    client.connect()
    yield client
    client.disconnect()


def receive_buffered_until(con, timeout=5.0):
    """Call receive_buffered() until it returns a package or ``timeout`` expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = con.receive_buffered()
        if state is not None:
            return state
        time.sleep(0.01)
    raise AssertionError("no data package received")


def test_connect_negotiates_protocol_version_2(controller, con):
    assert con.is_connected()
    assert controller.requested_protocol_versions == [2]


def test_connect_fails_when_protocol_version_is_rejected():
    with FakeController(VARIABLE_TYPES, protocol_versions=(1,)) as controller:
        client = rtde.RTDE("127.0.0.1", controller.port)
        try:
            with pytest.raises(rtde.RTDEException, match="negotiate"):
                client.connect()
        finally:
            client.disconnect()
        assert controller.requested_protocol_versions == [2]


def test_negotiate_protocol_version_1(controller, con):
    assert con.negotiate_protocol_version(rtde.RTDE_PROTOCOL_VERSION_1)
    assert controller.requested_protocol_versions == [2, 1]


def test_get_controller_version(con):
    assert con.get_controller_version() == (5, 23, 0, 12345)


def test_output_setup_sends_frequency_and_checks_types(controller, con):
    names = [name for name, _, _ in ALL_TYPES_OUTPUTS]
    types = [data_type for _, data_type, _ in ALL_TYPES_OUTPUTS]
    assert con.send_output_setup(names, types, frequency=500)
    assert controller.output_frequency == 500
    assert controller.output_types == types


def test_output_setup_rejects_type_mismatch(con):
    assert not con.send_output_setup(["timestamp"], ["INT32"])


def test_output_setup_raises_for_unknown_variable(con):
    with pytest.raises(ValueError, match="NOT_FOUND"):
        con.send_output_setup(["no_such_variable"])


def test_receive_decodes_every_wire_type(controller, con):
    names = [name for name, _, _ in ALL_TYPES_OUTPUTS]
    types = [data_type for _, data_type, _ in ALL_TYPES_OUTPUTS]
    values = [value for _, _, value in ALL_TYPES_OUTPUTS]
    assert con.send_output_setup(names, types)
    assert con.send_start()
    controller.send_data_package(values)

    state = con.receive()

    assert state.recipe_id == 1
    for name, data_type, value in ALL_TYPES_OUTPUTS:
        received = getattr(state, name)
        assert received == value, name
        assert type(received) is type(value), name


def test_receive_example_recipe(controller):
    config = rtde_config.ConfigFile(
        os.path.join(EXAMPLES_DIR, "record_configuration_v2.xml")
    )
    names, types = config.get_recipe("out")
    values = [sample_value(data_type, i) for i, data_type in enumerate(types)]
    controller.variable_types = dict(zip(names, types))

    client = rtde.RTDE("127.0.0.1", controller.port)
    client.connect()
    try:
        assert client.send_output_setup(names, types, frequency=125)
        assert client.send_start()
        controller.send_data_package(values)
        state = client.receive()
    finally:
        client.disconnect()

    assert [getattr(state, name) for name in names] == values


def test_receive_binary_returns_raw_values(controller, con):
    assert con.send_output_setup(["timestamp", "robot_mode"], ["DOUBLE", "INT32"])
    assert con.send_start()
    controller.send_data_package([1.5, 7])

    assert con.receive(binary=True) == b"\x3f\xf8" + b"\x00" * 6 + b"\x00\x00\x00\x07"


def test_receive_buffered_returns_packages_in_order(controller, con):
    assert con.send_output_setup(["timestamp"], ["DOUBLE"])
    assert con.send_start()
    for timestamp in (1.0, 2.0, 3.0):
        controller.send_data_package([timestamp])

    received = [receive_buffered_until(con).timestamp for _ in range(3)]

    assert received == [1.0, 2.0, 3.0]
    assert con.receive_buffered() is None


def test_receive_requires_output_setup(con):
    with pytest.raises(rtde.RTDEException, match="Output configuration"):
        con.receive()


def test_pause_stops_receiving(controller, con):
    assert con.send_output_setup(["timestamp"], ["DOUBLE"])
    assert con.send_start()
    assert controller.started
    assert con.send_pause()
    assert not controller.started
    with pytest.raises(rtde.RTDEException, match="inactive"):
        con.receive()


def test_send_inputs(controller, con):
    names = [name for name, _, _ in INPUTS]
    types = [data_type for _, data_type, _ in INPUTS]
    inputs = con.send_input_setup(names, types)
    assert inputs.recipe_id == 2
    for name, _, value in INPUTS:
        setattr(inputs, name, value)
    assert con.send_start()

    assert con.send(inputs)

    ((recipe_id, values),) = controller.wait_for_inputs(1)
    assert recipe_id == 2
    assert list(values) == [value for _, _, value in INPUTS]


def test_send_requires_started_synchronization(controller, con):
    inputs = con.send_input_setup(["input_int_register_0"])
    inputs.input_int_register_0 = 1

    assert con.send(inputs) is None
    assert controller.received_inputs == []


def test_input_setup_raises_when_input_is_in_use():
    with FakeController(
        VARIABLE_TYPES, inputs_in_use={"input_int_register_0"}
    ) as controller:
        client = rtde.RTDE("127.0.0.1", controller.port)
        client.connect()
        try:
            with pytest.raises(ValueError, match="already in use"):
                client.send_input_setup(["input_int_register_0"])
        finally:
            client.disconnect()


def test_read_properties(controller, con):
    controller.properties = {
        "v1.software.version": ("UINT64", (5 << 48) | (23 << 32) | (1 << 16) | 7),
        "v1.control_box.type": ("UINT32", (2 << 24) | (1 << 16)),
    }
    names = ["v1.software.version", "v1.control_box.type"]

    props = con.read_properties(names)

    assert decode_property(names[0], props[names[0]]) == {
        "major": 5,
        "minor": 23,
        "patch": 1,
        "build": 7,
    }
    assert decode_property(names[1], props[names[1]]) == {"type": 2, "subtype": 1}


def test_read_properties_reports_missing_property(controller, con):
    controller.properties = {"v1.software.version": ("UINT64", 1)}

    with pytest.raises(rtde.RTDEPropertyReadError) as excinfo:
        con.read_properties(["v1.software.version", "v1.no.such.property"])

    assert excinfo.value.tokens == {"v1.no.such.property": "NOT_FOUND"}


def test_controller_disconnect_raises_and_marks_disconnected(controller, con):
    assert con.send_output_setup(["timestamp"], ["DOUBLE"])
    assert con.send_start()

    controller.close()

    with pytest.raises(rtde.RTDEException):
        con.receive()
    assert not con.is_connected()

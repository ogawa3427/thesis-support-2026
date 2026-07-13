"""M5UnitSynth tone mappings for Python reuse."""

TONE_DICT: dict[int, int] = {
    0x1D: 64,   # NOTE_E4
    0x1B: 65,   # NOTE_F4
    0x06: 66,   # NOTE_FS4
    0x19: 67,   # NOTE_G4
    0x05: 68,   # NOTE_GS4
    0x11: 69,   # NOTE_A4
    0x10: 70,   # NOTE_AS4
    0x36: 71,   # NOTE_B4
    0x37: 72,   # NOTE_C5
    0x38: 73,   # NOTE_CS5
    0x87: 74,   # NOTE_D5
    0x04: 69,   # NOTE_A4
    0x16: 70,   # NOTE_AS4
    0x07: 71,   # NOTE_B4
    0x09: 72,   # NOTE_C5
    0x0A: 73,   # NOTE_CS5
    0x0B: 74,   # NOTE_D5
    0x0D: 75,   # NOTE_DS5
    0x0E: 76,   # NOTE_E5
    0x0F: 77,   # NOTE_F5
    0x33: 78,   # NOTE_FS5
    0x34: 79,   # NOTE_G5
    0x14: 74,   # NOTE_D5
    0x1A: 75,   # NOTE_DS5
    0x08: 76,   # NOTE_E5
    0x15: 77,   # NOTE_F5
    0x17: 78,   # NOTE_FS5
    0x1C: 79,   # NOTE_G5
    0x18: 80,   # NOTE_GS5
    0x0C: 81,   # NOTE_A5
    0x12: 82,   # NOTE_AS5
    0x13: 83,   # NOTE_B5
    0x2F: 84,   # NOTE_C6
    0x1E: 79,   # NOTE_G5
    0x1F: 80,   # NOTE_GS5
    0x20: 81,   # NOTE_A5
    0x21: 82,   # NOTE_AS5
    0x22: 83,   # NOTE_B5
    0x23: 84,   # NOTE_C6
    0x24: 85,   # NOTE_CS6
    0x25: 86,   # NOTE_D6
    0x26: 87,   # NOTE_DS6
    0x27: 88,   # NOTE_E6
    0x2D: 89,   # NOTE_F6
}


def scan_code_to_note(scan_code: int) -> int | None:
    """Return MIDI note number from scan code."""
    return TONE_DICT.get(scan_code)


NOTE_NUMBER_TO_NAME: dict[int, str] = {
    0: "REST",
    23: "B0",
    24: "C1",
    25: "CS1",
    26: "D1",
    27: "DS1",
    28: "E1",
    29: "F1",
    30: "FS1",
    31: "G1",
    32: "GS1",
    33: "A1",
    34: "AS1",
    35: "B1",
    36: "C2",
    37: "CS2",
    38: "D2",
    39: "DS2",
    40: "E2",
    41: "F2",
    42: "FS2",
    43: "G2",
    44: "GS2",
    45: "A2",
    46: "AS2",
    47: "B2",
    48: "C3",
    49: "CS3",
    50: "D3",
    51: "DS3",
    52: "E3",
    53: "F3",
    54: "FS3",
    55: "G3",
    56: "GS3",
    57: "A3",
    58: "AS3",
    59: "B3",
    60: "C4",
    61: "CS4",
    62: "D4",
    63: "DS4",
    64: "E4",
    65: "F4",
    66: "FS4",
    67: "G4",
    68: "GS4",
    69: "A4",
    70: "AS4",
    71: "B4",
    72: "C5",
    73: "CS5",
    74: "D5",
    75: "DS5",
    76: "E5",
    77: "F5",
    78: "FS5",
    79: "G5",
    80: "GS5",
    81: "A5",
    82: "AS5",
    83: "B5",
    84: "C6",
    85: "CS6",
    86: "D6",
    87: "DS6",
    88: "E6",
    89: "F6",
    90: "FS6",
    91: "G6",
    92: "GS6",
    93: "A6",
    94: "AS6",
    95: "B6",
    96: "C7",
    97: "CS7",
    98: "D7",
    99: "DS7",
    100: "E7",
    101: "F7",
    102: "FS7",
    103: "G7",
    104: "GS7",
    105: "A7",
    106: "AS7",
    107: "B7",
    108: "C8",
    109: "CS8",
    110: "D8",
    111: "DS8",
    0: "REST",
}

NOTE_NAME_TO_NUMBER: dict[str, int] = {name: num for num, name in NOTE_NUMBER_TO_NAME.items()}


def note_number_to_name(note_num: int) -> str | None:
    """Return note name from MIDI note number."""
    return NOTE_NUMBER_TO_NAME.get(note_num)


def note_name_to_number(note_name: str) -> int | None:
    """Return MIDI note number from note name."""
    return NOTE_NAME_TO_NUMBER.get(note_name)

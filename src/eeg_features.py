"""Shared trial-level DE extraction and dataset metadata reader."""

from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, sosfiltfilt


NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
BANDS = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 49))
WINDOW = 800
FILTERS = [butter(4, band, btype="bandpass", fs=200, output="sos") for band in BANDS]


def worksheet_rows(workbook):
    with ZipFile(workbook) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [
                "".join(text.text or "" for text in item.findall(".//s:t", NS))
                for item in root.findall("s:si", NS)
            ]
        root = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    rows = []
    for row in root.findall(".//s:row", NS):
        values = []
        for cell in row.findall("s:c", NS):
            value = cell.findtext("s:v", default="", namespaces=NS)
            if cell.get("t") == "s":
                value = shared[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(text.text or "" for text in cell.findall(".//s:t", NS))
            values.append(value.strip())
        rows.append(values)
    return rows


def trial_features(signal, channel_count=62):
    signal = np.asarray(signal, dtype=np.float64)
    if (signal.ndim != 2 or signal.shape[0] != channel_count or signal.shape[1] < WINDOW
            or not np.isfinite(signal).all()):
        raise ValueError(f"Expected a finite {channel_count}-channel EEG trial at least four seconds long.")
    signal = signal - signal.mean(axis=0, keepdims=True)
    windows = signal.shape[1] // WINDOW
    by_band = []
    for sos in FILTERS:
        filtered = sosfiltfilt(sos, signal, axis=1)[:, :windows * WINDOW]
        variance = filtered.reshape(channel_count, windows, WINDOW).var(axis=2)
        if np.any(variance <= 0):
            raise ValueError("Found a zero-variance EEG band in a trial.")
        by_band.append(0.5 * np.log(2 * np.pi * np.e * variance))
    de = np.stack(by_band, axis=2).transpose(1, 0, 2).reshape(windows, channel_count * len(BANDS)).astype(np.float32)
    return de.mean(axis=0, dtype=np.float64).astype(np.float32)

from __future__ import annotations

import os
from typing import Literal

import h5py
import numpy as np
import pandas as pd

from osiris_utils.utils import create_file_tags

__all__ = [
    "OsirisData",
    "OsirisGridFile",
    "OsirisRawFile",
    "OsirisHIST",
    "OsirisTIMINGS",
    "OsirisTrackFile",
]


class OsirisData:
    """
    Base class for handling OSIRIS simulation data files (HDF5, HIST and TIMINGS formats).

    This class provides common functionality for reading and managing basic attributes
    from OSIRIS output files. It serves as the parent class for specialized data handlers.

    Parameters
    ----------
    filename : str
        Path to the data file. Supported formats:
        - HDF5 files (.h5 extension)
        - HIST files (ending with _ene)
        - TIMINGS files (starting with timings)

    Attributes
    ----------
    dt : float
        Time step of the simulation [simulation units]
    dim : int
        Number of dimensions in the simulation (1, 2, or 3)
    time : list[float, str]
        Current simulation time and units as [value, unit_string]
    iter : int
        Current iteration number
    name : str
        Name identifier of the data field
    type : str
        Type of data (e.g., 'grid', 'particles')
    verbose : bool
        Verbosity flag controlling diagnostic messages (default: False)
    """

    def __init__(self, filename):
        self._filename = str(filename)

        self._verbose = False

        if self._filename.endswith(".h5"):
            self._open_file_hdf5(self._filename)
            self._load_basic_attributes(self._file)
        elif self._filename.endswith("_ene"):
            self._open_hist_file(self._filename)
        elif os.path.basename(self._filename).startswith("timings"):
            self._open_timings_file(self._filename)
        else:
            raise ValueError(
                "The file should be an HDF5 file with the extension .h5, a HIST file ending with \"_ene\", \
                or a timings files starting with \"timings\"."
            )

    def _load_basic_attributes(self, f: h5py.File) -> None:
        """Load common attributes from HDF5 file"""
        self._dt = float(f["SIMULATION"].attrs["DT"][0])
        self._dim = int(f["SIMULATION"].attrs["NDIMS"][0])
        self._time = [
            float(f.attrs["TIME"][0]),
            f.attrs["TIME UNITS"][0].decode("utf-8"),
        ]
        self._iter = int(f.attrs["ITER"][0])
        self._name = f.attrs["NAME"][0].decode("utf-8")
        self._type = f.attrs["TYPE"][0].decode("utf-8")

    def verbose(self, verbose: bool = True):
        """
        Set the verbosity of the class

        Parameters
        ----------
        verbose : bool, optional
            If True, the class will print messages, by default True when calling (False when not calling)
        """
        self._verbose = verbose

    def _open_file_hdf5(self, filename):
        """
        Open the OSIRIS output file with optimized cache settings.

        Parameters
        ----------
        filename : str
            The path to the HDF5 file.
        """
        if self._verbose:
            print(f"Opening file > {filename}")

        if not filename.endswith(".h5"):
            raise ValueError("The file should be an HDF5 file with the extension .h5")

        # Optimize HDF5 chunk cache for better performance
        # Increase cache from default 1MB to 10MB for large file access
        propfaid = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
        propfaid.set_cache(
            0,  # Meta cache elements (0 = use default)
            10485760,  # 10MB chunk cache (default is 1MB)
            0.75,  # Chunk cache preemption policy (0.75 = aggressive caching)
            0,  # Hash table size (0 = use default)
        )

        # Open file with optimized settings
        fid = h5py.h5f.open(filename.encode(), flags=h5py.h5f.ACC_RDONLY, fapl=propfaid)
        self._file = h5py.File(fid)

    def _open_hist_file(self, filename):
        self._df = pd.read_csv(filename, sep=r"\s+", comment="!", header=0, engine="python")

    def _open_timings_file(self, filename):
        self._df = pd.read_csv(
            filename,
            sep=r"\s{2,}",
            engine="python",
            header=1,
            skiprows=lambda i: i == 3,
            on_bad_lines="skip",
        )

        try:
            with open(filename) as f:
                line = f.readlines()[0]
            iteration = line.strip().split("=")[-1].strip()
            self._df.attrs["iterations"] = int(iteration)
        except Exception:
            print("Error reading iterations.")
            pass

    def _close_file(self):
        """
        Close the HDF5 file.
        """
        if self._verbose:
            print("Closing file")
        if self._file:
            self._file.close()

    @property
    def dt(self):
        return self._dt

    @property
    def dim(self):
        return self._dim

    @property
    def time(self):
        return self._time

    @property
    def iter(self):
        return self._iter

    @property
    def name(self):
        return self._name

    @property
    def type(self):
        return self._type


class OsirisGridFile(OsirisData):
    """
    Handles structured grid data from OSIRIS HDF5 simulations, including electromagnetic fields.

    Parameters
    ----------
    filename : str
        Path to OSIRIS HDF5 grid file (.h5 extension)

    Attributes
    ----------
    grid : np.ndarray
        Grid boundaries as ((x1_min, x1_max), (x2_min, x2_max), ...)
    nx : tuple
        Number of grid points per dimension (nx1, nx2, nx3)
    dx : np.ndarray
        Grid spacing per dimension (dx1, dx2, dx3)
    x : list[np.ndarray]
        Spatial coordinates arrays for each dimension
    axis : list[dict]
        Axis metadata with keys:
        - 'name': Axis identifier (e.g., 'x1')
        - 'units': Physical units (LaTeX formatted)
        - 'long_name': Descriptive name (LaTeX formatted)
        - 'type': Axis type (e.g., 'SPATIAL')
        - 'plot_label': Combined label for plotting
    data : np.ndarray
        Raw field data array (shape depends on simulation dimensions)
    units : str
        Field units (LaTeX formatted)
    label : str
        Field label/name (LaTeX formatted, e.g., r'$E_x$')
    """

    def __init__(self, filename, data_slice: slice | None = None, load_data: bool = True, metadata: bool = True):
        super().__init__(filename)

        variable_key = self._get_variable_key(self._file)
        self._FFTdata = None

        # Use dataset.shape to obtain sizes without loading full data when possible
        dset = self._file[variable_key]

        if not metadata:
            # Data-only read.  Parsing UNITS/LABEL/AXIS costs ~30 attribute reads
            # per file — a third of the time of a frame read — and a caller that
            # only wants the array (Diagnostic._read_index, whose grid metadata
            # already came from _load_attributes) throws every one of them away.
            self._units = self._label = None
            self._grid = self._nx = self._dx = self._x = self._axis = None
            self._offset_x = self._offset_t = None
            self._data = self._read_dataset(dset, data_slice) if load_data else None
            self._close_file()
            return

        self._units = self._file.attrs["UNITS"][0].decode("utf-8")
        self._label = self._file.attrs["LABEL"][0].decode("utf-8")

        # Staggering metadata (os-dutil-hdf5.f90): OFFSET_X in cells, one per
        # dimension; OFFSET_T in units of DT.  OSIRIS omits either when unset.
        attrs = self._file.attrs
        self._offset_x = np.atleast_1d(np.asarray(attrs["OFFSET_X"], dtype=float)) if "OFFSET_X" in attrs else None
        self._offset_t = float(np.asarray(attrs["OFFSET_T"]).ravel()[0]) if "OFFSET_T" in attrs else None

        axis = list(self._file["AXIS"].keys())
        if len(axis) == 1:
            self._grid = self._file["AXIS/" + axis[0]][()]
            # nx for 1D is dataset length along its only axis
            self._nx = dset.shape[0]
            self._dx = (self.grid[1] - self.grid[0]) / self.nx
            self._x = np.arange(self.grid[0], self.grid[1], self.dx)
        else:
            grid = []
            for ax in axis:
                grid.append(self._file["AXIS/" + ax][()])
            self._grid = np.array(grid)
            # use dataset.shape to avoid reading the whole dataset
            # dataset stored may need transpose to match expected ordering; preserve shape only
            self._nx = tuple(dset.shape[::-1]) if len(dset.shape) > 1 else (dset.shape[0],)
            self._dx = (self.grid[:, 1] - self.grid[:, 0]) / self.nx

            try:
                self._x = [np.arange(self.grid[i, 0], self.grid[i, 1], self.dx[i]) for i in range(self.dim)]
            except Exception:
                self._x = [np.arange(self.grid[i, 0], self.grid[i, 1], self.dx[i]) for i in range(1)]

        self._axis = []
        for ax in axis:
            axis_data = {
                "name": self._file["AXIS/" + ax].attrs["NAME"][0].decode("utf-8"),
                "units": self._file["AXIS/" + ax].attrs["UNITS"][0].decode("utf-8"),
                "long_name": self._file["AXIS/" + ax].attrs["LONG_NAME"][0].decode("utf-8"),
                "type": self._file["AXIS/" + ax].attrs["TYPE"][0].decode("utf-8"),
                "plot_label": rf'${self._file["AXIS/" + ax].attrs["LONG_NAME"][0].decode("utf-8")}$'
                + rf'$[{self._file["AXIS/" + ax].attrs["UNITS"][0].decode("utf-8")}]$',
            }
            self._axis.append(axis_data)

        # Only load data if explicitly requested. Otherwise keep a placeholder so metadata-only
        # initializations are cheap for large files.
        self._data = self._read_dataset(dset, data_slice) if load_data else None

        self._close_file()

    @staticmethod
    def _read_dataset(dset, data_slice):
        """Read *dset* (optionally sliced) in OSIRIS axis order (nx1, ..., nx_last)."""
        # Handle partial slicing by padding with (slice(None),)
        if data_slice is not None:
            if not isinstance(data_slice, tuple):
                data_slice = (data_slice,)

            # Check if we need to pad
            ndims = len(dset.shape)
            if len(data_slice) < ndims:
                data_slice = data_slice + (slice(None),) * (ndims - len(data_slice))

        # data slice should be transposed to match data storage order [x, y, z] to [z, y, x]
        data_slice = data_slice[::-1] if data_slice is not None and len(dset.shape) > 1 else data_slice

        if data_slice is None and len(dset.shape) > 1:
            # HDF5 stores data in (nx_last, ..., nx1) C-order (OSIRIS convention).
            # Read into a plain C-contiguous buffer, then transpose to (nx1, ..., nx_last).
            # np.ascontiguousarray makes the transposed result C-contiguous in one copy —
            # the same total allocation as before. Do NOT try to save that copy by reading
            # straight into a transposed view: read_direct(buf.T) raises "Array must be
            # C-contiguous and writable", since buf.T is Fortran-contiguous whenever more
            # than one axis has extent > 1.
            return np.ascontiguousarray(dset[()].T)
        if data_slice is None:
            return dset[()]
        return np.ascontiguousarray(dset[data_slice].T)

    def _get_variable_key(self, f: h5py.File) -> str:
        return next(k for k in f.keys() if k not in {"AXIS", "SIMULATION"})

    # Getters
    @property
    def grid(self):
        return self._grid

    @property
    def nx(self):
        return self._nx

    @property
    def dx(self):
        return self._dx

    @property
    def x(self):
        return self._x

    @property
    def axis(self):
        return self._axis

    @property
    def offset_x(self) -> np.ndarray | None:
        """``OFFSET_X``: position of the stored points inside their cell, in cells, shape (dim,). None if absent."""
        return self._offset_x

    @property
    def offset_t(self) -> float | None:
        """``OFFSET_T``: time of the data relative to ``TIME``, in units of DT. None if absent."""
        return self._offset_t

    @property
    def data(self):
        return self._data

    @property
    def units(self):
        return self._units

    @property
    def label(self):
        return self._label

    # Setters
    @data.setter
    def data(self, data):
        self._data = data

    def __str__(self):
        # write me a template to print with the name, label, units, time, iter, grid, nx, dx, axis, dt, dim in a logical way
        return (
            rf"{self.name}"
            + "\n"
            + rf"Time: [{self.time[0]} {self.time[1]}], dt = {self.dt}"
            + "\n"
            + f"Iteration: {self.iter}"
            + "\n"
            + f"Grid: {self.grid}"
            + "\n"
            + f"dx: {self.dx}"
            + "\n"
            + f"Dimensions: {self.dim}D"
        )

    def __array__(self):
        return np.asarray(self.data)


class OsirisRawFile(OsirisData):
    """
    Class to read the raw data from an OSIRIS HDF5 file.

    Parameters
    ----------
    filename : str
        Path to OSIRIS HDF5 RAW file (.h5 extension)
    quants : list[str], optional
        Datasets to read, e.g. ``["x1", "p1"]``. Default None reads every dataset.
        The metadata (``quants``, ``units``, ``labels``, ``axis``) always covers the whole file.

    Attributes:
    -----------
    axis : dict[str, dict[str, str]]
        Dictionary where each key is a dataset name, and each value is another dictionary containing:
            - 'name' (str): Short name of the quantity (e.g., 'x1', 'ene')
            - 'units' (str): Units (LaTeX formatted, e.g., 'c/\\omega_{pe}', 'm_e c^2')
            - 'long_name' (str): Descriptive name (LaTeX formatted, e.g., 'x_1', 'En2')
    data : dict[str, np.ndarray]
        Dataset values indexed by dataset name (quants).
    dim : int
        Number of spatial dimensions.
    dt : float
        Time step between iterations.
    grid : np.ndarray
        Grid boundaries as ((x1_min, x1_max), (x2_min, x2_max), ...)
    iter : int
        Iteration number corresponding to the data.
    name : str
        Name of the species.
    time : list[float, str]
        Simulation time and its units (e.g., [12.5, '1/\\omega_{pe}']).
    type : str
        Type of data (e.g., 'particles' for raw files).
    labels : list[str]
        Field labels/names (LaTeX formatted, e.g., 'x_1')
    quants : list[str]
        field names of the data
    units : list[str]
        Units of each field of the data (LaTeX formatted, e.g., 'c/\\omega_{pe}')

    Example
    -------
        >>> import osiris_utils as ou
        >>> raw = ou.raw = ou.OsirisRawFile("path/to/raw/file.h5")
        >>> print(raw.data.keys())
        >>> # Access x1 position of first 10 particles
        >>> print(raw.data[\"x1\"][0:10])
        >>> # Read only the positions and longitudinal momenta
        >>> raw = ou.OsirisRawFile("path/to/raw/file.h5", quants=["x1", "p1"])
        >>> # Write beautiful labels and units
        >>> print("${} = $".format(raw.labels[\"x1\"]) + "$[{}]$".format(track.units[\"x1\"]))
    """

    def __init__(self, filename, quants: list[str] | None = None):
        super().__init__(filename)

        self._grid = np.array([
            self._file["SIMULATION"].attrs["XMIN"],
            self._file["SIMULATION"].attrs["XMAX"],
        ]).T

        self._quants = [byte.decode("utf-8") for byte in self._file.attrs["QUANTS"][:]]
        units_list = [byte.decode("utf-8") for byte in self._file.attrs["UNITS"][:]]
        labels_list = [byte.decode("utf-8") for byte in self._file.attrs["LABELS"][:]]
        self._units = dict(zip(self._quants, units_list, strict=False))
        self._labels = dict(zip(self._quants, labels_list, strict=False))

        self._axis = {q: {"name": q, "units": self._units[q], "long_name": self._labels[q]} for q in self._quants}

        # Each quantity is its own contiguous dataset, so reading a subset cuts the bytes read from disk.
        if quants is None:
            quants = [key for key in self._file.keys() if key != "SIMULATION"]
        missing = [q for q in quants if q not in self._file]
        if missing:
            self._close_file()
            raise ValueError(f"Quantities {missing} not in {self._filename}. Options are {self._quants}.")
        self._data = {q: self._file[q][()] for q in quants}

        # Every dataset above is materialised into self._data, so the handle is
        # no longer needed. Without this, looping over many RAW dumps leaks one
        # file descriptor per file and eventually hits the open-file limit.
        self._close_file()

    def raw_to_file_tags(self, filename, type: Literal["all", "random"] = "all", n_tags=10, mask=None):
        """
        Function to write a file_tags file from raw data.
        this file is used to choose particles for the OSIRIS track diagnostic.

        Parameters
        ----------
        filename : str
            Path to the output file where tags will be stored.
        type : {'all', 'random'}, optional
            Selection mode for tags:
            - 'all': Includes all available tags.
            - 'random': Randomly selects `n_tags` tags.
        n_tags : int, optional
            Number of tags to randomly select when `type` is 'random'. Default is 10.
        mask : np.ndarray, optional
            Boolean mask array applied to filter valid tags before selection.

        Returns
        ------
        A file_tags file with path \"filename\" to be used for the OSIRIS track diagnostic.

        Notes
        -----
            The first element of the tag of a particle that is already being tracked is negative,
            so we apply the absolute function when generating the file

        """

        if mask is not None:
            # Apply mask to select certain tags
            if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape[0] != self.data["tag"].shape[0]:
                raise ValueError("Mask must be a boolean NumPy array of the same length as 'tag'.")
            filtered_indices = np.where(mask)[0]
            filtered_tags = self.data["tag"][filtered_indices]
        else:
            filtered_tags = self.data["tag"]

        if type == "all":
            tags = filtered_tags
        elif type == "random":
            if len(filtered_tags) < n_tags:
                raise ValueError("Not enough tags to sample from.")
            rng = np.random.default_rng()
            random_indices = rng.choice(len(filtered_tags), size=n_tags, replace=False)
            tags = filtered_tags[random_indices]
        else:
            raise TypeError("Invalid type", type)

        create_file_tags(filename, tags)
        print("Tag_file created: ", filename)

    # Getters
    @property
    def grid(self):
        return self._grid

    @property
    def data(self):
        return self._data

    @property
    def units(self):
        return self._units

    @property
    def labels(self):
        return self._labels

    @property
    def quants(self):
        return self._quants

    @property
    def axis(self):
        return self._axis


class OsirisHIST(OsirisData):
    """
    Class to read the data from an OSIRIS HIST file.

    Input
    -----
    filename: the path to the HIST file

    Attributes
    ----------
    filename: the path to the file
        str
    df: the data in a pandas DataFrame
        pandas.DataFrame
    """

    def __init__(self, filename):
        super().__init__(filename)

    @property
    def df(self):
        return self._df


class OsirisTIMINGS(OsirisData):
    """
    Class to read the data from an OSIRIS TIMINGS file.

    Input
    -----
    filename: the path to the TIMINGS file

    Attributes
    ----------
    filename: the path to the file
        str
    df: the data in a pandas DataFrame
        pandas.DataFrame
    iterations: number of iterations in the run
        int
    """

    def __init__(self, filename):
        super().__init__(filename)

    @property
    def df(self):
        return self._df

    @property
    def iterations(self):
        return self._df.attrs["iterations"]


class OsirisTrackFile(OsirisData):
    """
    Handles structured track data from OSIRIS HDF5 simulations.

    Parameters
    ----------
    filename : str
        Path to OSIRIS HDF5 track file (.h5 extension)

    Attributes
    ----------
    data: numpy.ndarray of shape (num_particles, num_time_iter),
        dtype = [(field_name, float) for field_name in field_names]
        A structured numpy array with the track data
        Accessed as data[particles, time_iters][quant]
    grid : np.ndarray
        Grid boundaries as ((x1_min, x1_max), (x2_min, x2_max), ...)
    labels : list[str]
        Field labels/names (LaTeX formatted, e.g., 'x_1')
    num_particles : int
        Number of particlest tracked, they are accessed from 0 to num_particles-1
    num_time_iters : int
        Number of time iteratis, they are accessed from 0 to num_time_iters-1
    quants : list[str]
        field names of the data
    units : list[str]
        Units of each field of the data (LaTeX formatted, e.g., 'c/\\omega_{pe}')

    Example
    -------
        >>> import osiris_utils as ou
        >>> track = ou.OsirisTrackFile(path/to/track_file.h5)
        >>> print(track.data[0:10, :]["x1"]) # Access x1 position of first 10 particles over all time steps

    Pass ``load_data=False`` to read only the metadata (quantities, units,
    particle and iteration counts) without the data itself, or
    ``quants=["x1", "p1"]`` to read only those columns: ``data`` then has just
    those fields, while ``quants``/``units``/``labels`` still describe the whole file.
    """

    def __init__(self, filename, load_data: bool = True, quants: list[str] | None = None):
        super().__init__(filename)

        self._grid = np.array([
            self._file["SIMULATION"].attrs["XMIN"],
            self._file["SIMULATION"].attrs["XMAX"],
        ]).T

        self._quants = [byte.decode("utf-8") for byte in self._file.attrs["QUANTS"][1:]]
        units_list = [byte.decode("utf-8") for byte in self._file.attrs["UNITS"][1:]]
        labels_list = [byte.decode("utf-8") for byte in self._file.attrs["LABELS"][1:]]
        self._units = dict(zip(self._quants, units_list, strict=False))
        self._labels = dict(zip(self._quants, labels_list, strict=False))

        self._num_particles = self._file.attrs["NTRACKS"][0]

        indexes = get_track_indexes(self._file["itermap"][:], self._num_particles)
        self._num_time_iters = indexes.shape[1]
        self._data = None
        if load_data:
            dset = self._file["data"]
            if quants is None:
                self._data = reorder_track_data(dset[()], indexes, self._quants)
            else:
                missing = [q for q in quants if q not in self._quants]
                if missing:
                    self._close_file()
                    raise ValueError(f"Quantities {missing} not in {self._filename}. Options are {self._quants}.")
                # h5py column selection needs increasing indices, so fields come out in file order
                cols = sorted({self._quants.index(q) for q in quants})
                self._data = reorder_track_data(dset[:, cols], indexes, [self._quants[c] for c in cols])
            if "t" in self._data.dtype.names:
                self._time = self._data[0]["t"]
        self._close_file()

    def _load_basic_attributes(self, f: h5py.File) -> None:
        """Load common attributes from HDF5 file"""
        self._dt = float(f["SIMULATION"].attrs["DT"][0])
        self._dim = int(f["SIMULATION"].attrs["NDIMS"][0])
        self._time = None
        self._iter = None
        self._name = f.attrs["NAME"][0].decode("utf-8")
        self._type = f.attrs["TYPE"][0].decode("utf-8")

    # Getters
    @property
    def grid(self):
        return self._grid

    @property
    def data(self):
        return self._data

    @property
    def units(self):
        return self._units

    @property
    def labels(self):
        return self._labels

    @property
    def quants(self):
        return self._quants

    @property
    def num_particles(self):
        return self._num_particles

    @property
    def num_time_iters(self):
        return self._num_time_iters

    # Setters
    @data.setter
    def data(self, data):
        self._data = data

    def __str__(self):
        return (
            f"{self.name}\n"
            f"Tracks: {self.num_particles} particles x {self.num_time_iters} iterations\n"
            f"Quantities: {self.quants}\n"
            f"Grid: {self.grid}\n"
            f"Dimensions: {self.dim}D"
        )

    def __array__(self):
        return np.asarray(self.data)


def reorder_track_data(unordered_data: np.ndarray, indexes: np.ndarray, field_names: list[str]) -> np.ndarray:
    """The rows of a track file's ``data`` dataset as a structured (num_particles, num_time_iter) array.

    Parameters
    ----------
    unordered_data : np.ndarray
        The ``data`` dataset, one row per (particle, time) point, one column per quantity.
    indexes : np.ndarray
        Output of :func:`get_track_indexes`, the data row of every (particle, time) point.
    field_names : list[str]
        Names of the columns, e.g. ``[q.decode() for q in file.attrs["QUANTS"][1:]]``.

    Returns
    -------
    np.ndarray
        Structured array, ``data[particle, time][quantity]``, one float field per column.
    """
    unordered_data = np.asarray(unordered_data, dtype=float)
    if unordered_data.shape[1] != len(field_names):
        raise ValueError(f"Track data has {unordered_data.shape[1]} columns, but {len(field_names)} names were given.")
    if unordered_data.shape[0] != indexes.size:
        raise ValueError(f"Track data has {unordered_data.shape[0]} rows, but the itermap describes {indexes.size}.")
    out = np.empty(indexes.shape, dtype=np.dtype([(name, float) for name in field_names]))
    # All fields are float64 and packed, so the structured array is also a plain (rows, columns) float array:
    # gather straight into it. indexes is a permutation of the rows, so mode="clip" never clips; it only
    # skips the bounds-check buffer that the default mode="raise" allocates when out= is given.
    rows = out.reshape(-1).view(float).reshape(indexes.size, len(field_names))  # (num_particles * num_time_iters, nq)
    np.take(unordered_data, indexes.reshape(-1), axis=0, out=rows, mode="clip")
    return out


def get_track_indexes(itermap: np.ndarray, num_particles: int) -> np.ndarray:
    """Data row of every (particle, time) point of a track file, shape (num_particles, num_time_iters).

    OSIRIS writes each particle's points in chunks, one ``itermap`` row
    ``(particle, npoints, nstart)`` per chunk, interleaved between particles,
    each particle's chunks in time order. Sorting only the M chunks by particle
    (stable, so time order is kept) lists the output slots in order: with every
    track the same length, the running total of chunk lengths in that order is
    each chunk's first slot, and inside a chunk slot and data row advance
    together. O(N + M log M) for N data rows, against O(N log N) for sorting
    the rows themselves.

    TODO: take nstart into account (particles that are not initialised at t=0).
    """
    itermap = np.asarray(itermap, dtype=np.int64)
    particle, npoints = itermap[:, 0], itermap[:, 1]  # (M,)
    counts = np.bincount(particle - 1, weights=npoints, minlength=num_particles)  # (num_particles,) points per particle
    if counts.min() != counts.max():
        raise ValueError(f"Tracks of different lengths ({counts.min():.0f} to {counts.max():.0f} points) cannot be stacked.")

    first_row = np.cumsum(npoints) - npoints  # (M,) first data row of each chunk
    order = np.argsort(particle, kind="stable")
    first_slot = np.cumsum(npoints[order]) - npoints[order]  # (M,) first output slot, particle-sorted
    # row - slot is constant inside a chunk: expand it per slot and add the slot number
    indexes = np.repeat(first_row[order] - first_slot, npoints[order])  # (N,)
    indexes += np.arange(indexes.size)
    return indexes.reshape(num_particles, -1)

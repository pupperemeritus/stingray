from collections.abc import Iterable
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from .base import StingrayTimeseries
from .events import EventList
from .fourier import normalize_periodograms
from .gti import create_gti_mask, cross_two_gtis
from .lightcurve import Lightcurve
from .lombscargle import LombScargleCrossspectrum, _autofrequency, _ls_cross
from .utils import simon
from .varenergyspectrum import _energy_bands_to_lightcurves, _energy_spec_to_edges

__all__ = ["MultibandLombScargleCrossspectrum", "MultibandLombScarglePowerspectrum"]


def _lightcurves_from_timeseries(
    ts, flux_attrs, error_flux_attrs=None, skip_checks=False, gti=None
):
    """Split a :class:`stingray.StingrayTimeseries` into one light curve per band.

    Parameters
    ----------
    ts : :class:`stingray.StingrayTimeseries`
        The time series holding the bands as separate array attributes.

    flux_attrs : str or iterable of str
        The attribute of ``ts`` holding one band, or one attribute name per band.

    Other Parameters
    ----------------
    error_flux_attrs : str, iterable of str or ``None``, optional
        The attributes holding the uncertainties, one entry per band. An entry
        can be ``None`` for a band without uncertainties, which is then treated
        as Poisson data.

    skip_checks : bool, default False
        Skip the checks in the :class:`stingray.lightcurve.Lightcurve`
        constructor, for unevenly sampled time stamps.

    gti : ``[[gti0_0, gti0_1], ...]``, optional, default ``None``
        Good time intervals to use instead of the ones in ``ts``.

    Returns
    -------
    lcs : list of :class:`stingray.lightcurve.Lightcurve`
        One light curve per band, in the order of ``flux_attrs``.

    band_labels : list of str
        The names of the flux attributes.
    """
    if not isinstance(ts, StingrayTimeseries):
        raise TypeError("The input time series must be a StingrayTimeseries object")

    flux_attrs = [flux_attrs] if isinstance(flux_attrs, str) else list(flux_attrs)
    if len(flux_attrs) == 0:
        raise ValueError("flux_attrs must contain at least one band")

    if error_flux_attrs is None:
        error_flux_attrs = [None] * len(flux_attrs)
    elif isinstance(error_flux_attrs, str):
        error_flux_attrs = [error_flux_attrs]
    else:
        error_flux_attrs = list(error_flux_attrs)
    if len(error_flux_attrs) != len(flux_attrs):
        raise ValueError("error_flux_attrs must have the same length as flux_attrs")

    lcs = []
    for flux_attr, error_flux_attr in zip(flux_attrs, error_flux_attrs):
        counts = getattr(ts, flux_attr, None)
        if counts is None:
            raise ValueError(f"The time series has no {flux_attr!r} attribute")
        err = None
        err_dist = "poisson"
        if error_flux_attr is not None:
            err = getattr(ts, error_flux_attr, None)
            if err is None:
                raise ValueError(f"The time series has no {error_flux_attr!r} attribute")
            err_dist = "gauss"
        lcs.append(
            Lightcurve(
                ts.time,
                counts,
                err=err,
                err_dist=err_dist,
                gti=ts.gti if gti is None else gti,
                dt=ts.dt,
                mjdref=ts.mjdref,
                # Without a bin time the even-sampling check in Lightcurve has
                # nothing to compare the time steps to.
                skip_checks=skip_checks or not ts.dt,
            )
        )
    return lcs, list(flux_attrs)


def _reject_single_band_only_args(
    ts2=None,
    flux_attr=None,
    error_flux_attr=None,
    segment_size=None,
    power_type="all",
    silent=False,
    fullspec=False,
    use_common_mean=True,
    channels_overlap=False,
):
    """Reject arguments that only the single-band ``from_stingray_timeseries`` uses.

    The multiband loader shares the parameter list of
    :meth:`stingray.crossspectrum.Crossspectrum.from_stingray_timeseries` so that
    the two can be overridden interchangeably, but the two time series, single
    flux attribute and averaging options of that loader have no multiband
    meaning. Silently ignoring them would produce a spectrum built from the
    wrong data, so they must be left at their defaults.
    """
    offending = []
    for name, value in [
        ("ts2", ts2),
        ("flux_attr", flux_attr),
        ("error_flux_attr", error_flux_attr),
        ("segment_size", segment_size),
    ]:
        # StingrayTimeseries.__eq__ raises for non-timeseries operands, so
        # compare against None by identity instead of by equality.
        if value is not None:
            offending.append(name)
    if power_type != "all":
        offending.append("power_type")
    if silent:
        offending.append("silent")
    if fullspec:
        offending.append("fullspec")
    if not use_common_mean:
        offending.append("use_common_mean")
    if channels_overlap:
        offending.append("channels_overlap")
    if offending:
        raise TypeError(
            f"{', '.join(offending)} only applies to the single-band loaders and must be"
            " left at its default. For a multiband spectrum, pass one time series and"
            " flux_attrs=['band0', 'band1', ...], with optional error_flux_attrs and"
            " band_labels."
        )


def _multiband_from_stingray_timeseries(
    cls,
    ts,
    flux_attrs,
    error_flux_attrs=None,
    band_labels=None,
    norm="none",
    gti=None,
    method="fast",
    min_freq=None,
    max_freq=None,
    df=None,
    oversampling=5,
    skip_checks=False,
):
    """Build a multiband spectrum of class ``cls`` from a time series."""
    if not isinstance(ts, StingrayTimeseries):
        raise TypeError("The input time series must be a StingrayTimeseries object")
    if (ts.dt is None or ts.dt == 0) and max_freq is None:
        raise ValueError("The time series has no dt. Set ts.dt or pass max_freq")

    lcs, default_labels = _lightcurves_from_timeseries(
        ts,
        flux_attrs,
        error_flux_attrs=error_flux_attrs,
        skip_checks=skip_checks,
        gti=gti,
    )
    if band_labels is None:
        band_labels = default_labels
    else:
        band_labels = list(band_labels)
        if len(band_labels) != len(lcs):
            raise ValueError("band_labels must have the same length as flux_attrs")

    return cls(
        lcs,
        band_labels=band_labels,
        norm=norm,
        method=method,
        min_freq=min_freq,
        max_freq=max_freq,
        df=df,
        oversampling=oversampling,
        skip_checks=skip_checks,
    )


class MultibandLombScargleCrossspectrum(LombScargleCrossspectrum):
    r"""Multiband Lomb-Scargle cross spectrum.

    Calculate the Lomb-Scargle cross spectrum of every ordered pair of bands of
    the same object, and store them in a complex matrix with shape
    ``(n_bands, n_bands, len(freq))``. Entry ``(i, j)`` at frequency ``f`` is

    .. math::

        C_{ij}(f) = F_i(f) F_j^*(f),

    where ``F_i`` is the Lomb-Scargle Fourier transform of band ``i``. The
    diagonal entries are the single-band powers, ``|F_i(f)|^2``; the matrix is
    Hermitian, and the multiband periodogram takes its diagonal, like the
    single-band periodogram is the ``data1 = data2`` case of a cross spectrum.

    Each entry is calculated only on the intersection of the two bands' GTIs.
    A pair without overlapping GTIs, or with fewer than three retained bins in
    the overlap, has no cross spectrum; its entry is ``NaN``, and
    :meth:`lag_spectrum` raises ``ValueError`` when such an entry is needed.
    Asynchronous GTIs across bands are therefore allowed.

    :meth:`lag_spectrum` returns each band's time lag with respect to a
    reference band, from the phase of the corresponding matrix entry. Cross
    spectra, coherence, and lag uncertainties are not returned.

    Parameters
    ----------
    data: :class:`stingray.events.EventList` or iterable of :class:`stingray.lightcurve.Lightcurve`
        The dataset for the bands of interest. If an :class:`EventList`, the
        bands are energy bands, selected with ``energy_spec``. If an iterable of
        light curves, each element is one band (for example, different
        instruments or observations).

    Other Parameters
    ----------------
    band_labels: iterable of str, optional, default ``None``
        The labels of the bands, matched by index. Only used when ``data`` is an
        iterable of light curves, in which case the labels are arbitrary. When
        ``data`` is an :class:`EventList`, the bands are labelled by their
        energy range instead, and this parameter is ignored.

    norm: {``frac``, ``abs``, ``leahy``, ``none``}, string, optional, default ``none``
        The normalization of the cross spectrum.

    method: {``fast``, ``slow``}, string, optional, default ``fast``
        The method to be used by the Lomb-Scargle Fourier Transformation
        function. ``fast`` uses the optimized Press and Rybicki O(n*log(n))
        algorithm, while ``slow`` uses the original O(n^2) algorithm.

    dt: float
        The time resolution of the light curve. Only needed when constructing
        light curves in the case where ``data`` is an :class:`EventList`.

    energy_spec: tuple ``(elow, ehigh, nbins, "lin"|"log")`` or list of edges
        The energy specification of the bands. A tuple is decoded by
        :func:`stingray.varenergyspectrum._decode_energy_specification`; a list
        or array is used as explicit, possibly non-uniform, band edges. Only
        used when ``data`` is an :class:`EventList`.

    use_pi: bool, default ``False``
        Use channel instead of energy in the energy filter. Only used when
        ``data`` is an :class:`EventList`.

    skip_checks: bool
        Skip initial checks, for speed or other reasons (you need to trust your
        inputs!)

    min_freq : float
        Minimum frequency to take the Lomb-Scargle Fourier Transform

    max_freq: float
        Maximum frequency to take the Lomb-Scargle Fourier Transform

    df : float
        The frequency resolution of the final cross spectrum. Defaults to 1 / length.

    oversampling : float, optional, default: 5
        Interpolation Oversampling Factor (for the fast algorithm)

    Attributes
    ----------
    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples.

    power: numpy.ndarray, shape ``(n_bands, n_bands, len(freq))``
        The array of normalized cross spectra (complex numbers).

    power_err: numpy.ndarray
        Always ``None``: no error is defined for the cross spectra.

    unnorm_power: numpy.ndarray, shape ``(n_bands, n_bands, len(freq))``
        The array of unnormalized cross spectra, before normalization.

    cross_matrix: numpy.ndarray, shape ``(n_bands, n_bands, len(freq))``
        The unnormalized cross-spectral matrix. :meth:`lag_spectrum` uses it.

    n_bands: int
        The number of bands.

    band_labels: list
        The labels of the bands.

    energy_edges: numpy.ndarray or ``None``
        The edges of the energy bands, if ``data`` is an :class:`EventList`.

    energy_intervals: list of tuples or ``None``
        The lower and upper edge of each energy band, in the same order as
        ``band_labels``.

    energy: numpy.ndarray or ``None``
        The centers of the energy bands.

    lcs: list of :class:`stingray.lightcurve.Lightcurve`
        The light curves of the single bands.

    df: float
        The frequency resolution.

    m: int
        The number of averaged cross spectra in each bin. Always 1.

    n: int
        The maximum number of bins among the input light curves. Fractional
        and absolute normalization require all bands to have the same bin
        count.

    nphots: float
        The geometric mean of the number of photons in each light curve.

    dt: float
        The minimum time resolution of the light curves.

    norm: str
        The normalization of the cross spectrum.

    method: str
        The method used for the Lomb-Scargle Fourier Transformation.

    Examples
    --------
    >>> import numpy as np
    >>> from stingray import Lightcurve
    >>> from stingray.multiband_lombscargle import MultibandLombScargleCrossspectrum
    >>> time = np.sort(np.random.RandomState(20150907).uniform(0, 100, 500))
    >>> freq_true = 0.3
    >>> lcs = [
    ...     Lightcurve(
    ...         time,
    ...         10 + 5 * np.sin(2 * np.pi * freq_true * time),
    ...         dt=0.1,
    ...         skip_checks=True,
    ...     )
    ...     for _ in range(3)
    ... ]
    >>> mbc = MultibandLombScargleCrossspectrum(lcs)
    >>> mbc.unnorm_power.shape[0:2]
    (3, 3)
    >>> freq, lag, lag_err = mbc.lag_spectrum()
    >>> lag.shape[0]
    3
    >>> bool(np.allclose(lag[0], 0))
    True
    >>> lag_err is None
    True

    References
    ----------
    .. [1] Lomb, N. R. “Least-squares frequency analysis of unequally spaced
       data.” *Ap&SS* 39, 447–462 (1976).
    .. [2] Scargle, J. D. “Studies in astronomical time series analysis. II.
       Statistical aspects of spectral analysis of unevenly spaced data.”
       *ApJ* 263, 835–853 (1982).
    .. [3] Press, W. H. & Rybicki, G. B. “Fast algorithm for spectral analysis
       of unevenly sampled data.” *ApJ* 338, 277 (1989).
    .. [4] VanderPlas, J. & Ivezić, Ž. “Periodograms for Multiband Astronomical
       Time Series.” *ApJ* 812(1), 18 (2015).
       https://arxiv.org/abs/1502.01344.
    .. [5] Bendat, J. S. & Piersol, A. G. *Random Data: Analysis and Measurement
       Procedures*, 4th ed. Wiley (2011).
    """

    main_array_attr = "freq"
    type = "crossspectrum"
    not_array_attr = [
        "energy",
        "energy_intervals",
        "energy_edges",
        "cross_matrix",
        "band_powers",
        "band_weights",
        "power_sumsq",
    ]

    freq: Optional[np.ndarray]
    power: Optional[np.ndarray]
    unnorm_power: Optional[np.ndarray]
    cross_matrix: Optional[np.ndarray]
    df: Optional[float]
    dt: Optional[float]
    n: Optional[int]
    nphots: Optional[float]
    lcs: Optional[List[Lightcurve]]
    band_labels: Optional[List[Any]]
    n_bands: Optional[int]
    energy_edges: Optional[np.ndarray]
    energy_intervals: Optional[List[Any]]
    energy: Optional[np.ndarray]

    def __init__(
        self,
        data: Optional[Union[EventList, Iterable]] = None,
        band_labels: Optional[Iterable] = None,
        norm: str = "none",
        method: str = "fast",
        dt: Optional[float] = None,
        energy_spec: Optional[tuple] = None,
        use_pi: bool = False,
        min_freq: Optional[float] = None,
        max_freq: Optional[float] = None,
        df: Optional[float] = None,
        oversampling: int = 5,
        skip_checks: bool = False,
    ):
        self._type = None
        if data is None:
            self._initialize_empty()
            self._initialize_multiband_empty()
            return
        if not isinstance(data, EventList) and isinstance(data, Iterable):
            data = list(data)
        norm = norm.lower() if isinstance(norm, str) else norm

        if not skip_checks:
            self._initial_checks(data, norm, method, oversampling, min_freq, max_freq)

        lcs, band_labels = self._lcs_from_input(data, dt, energy_spec, use_pi, band_labels)
        lcs = [lc.apply_gtis(inplace=False) for lc in lcs]
        if not lcs:
            raise ValueError("The input data must contain at least one band")

        for label, lc in zip(band_labels, lcs):
            if lc.n == 0:
                raise ValueError(f"Band {label!r} has no bins inside its GTIs")
            if lc.n < 3 or lc.time[-1] <= lc.time[0]:
                raise ValueError(f"Band {label!r} needs at least 3 distinct bins inside its GTIs")

        self.lcs = lcs
        self.band_labels = band_labels
        n_bands = len(lcs)
        self.n_bands = n_bands

        n_bins, nphots, variance = self._pooled_arrays(norm, lcs)
        dt_common = float(np.min([lc.dt for lc in lcs]))
        tstart = min(lc.time[0] for lc in lcs)
        tend = max(lc.time[-1] for lc in lcs)
        length = float(tend - tstart)

        freq_grid = np.asarray(
            _autofrequency(
                min_freq=min_freq,
                max_freq=max_freq,
                df=df,
                dt=dt_common,
                length=length,
                nyquist_factor=1,
            )
        )
        if freq_grid.size == 0:
            raise ValueError("The frequency range produces an empty frequency grid")

        # Resolve the defaults once so every band uses exactly the same grid.
        df_eff = float(1 / length if df is None or df <= 0 else df)
        max_freq_eff = float(0.5 / dt_common if max_freq is None else max_freq)
        min_freq_eff = float(df_eff / 2 if min_freq is None or min_freq <= 0 else min_freq)

        cross_matrix = self._cross_matrix(lcs, freq_grid, method, oversampling)

        self.freq = freq_grid
        self.n = n_bins
        self.dt = dt_common
        self.nphots = nphots
        self.nphots1 = nphots
        self.nphots2 = nphots
        self.method = method
        self.oversampling = oversampling
        self.min_freq = min_freq_eff
        self.max_freq = max_freq_eff
        self.fullspec = False
        self.power_type = "all"
        self.k = 1
        self.m = 1
        self.power_err = None
        self.variance = variance
        self.variance1 = variance
        self.variance2 = variance
        self.err_dist = (
            "poisson" if all(lc.err_dist.lower() == "poisson" for lc in lcs) else "gauss"
        )
        self.norm = norm
        self.df = freq_grid[1] - freq_grid[0] if freq_grid.size > 1 else df_eff
        self.cross_matrix = cross_matrix
        self.unnorm_power = cross_matrix
        self.power = normalize_periodograms(
            cross_matrix,
            dt_common,
            n_bins,
            nphots / n_bins,
            n_ph=nphots,
            variance=variance,
            norm=norm,
            power_type="all",
        )

    @staticmethod
    def _cross_matrix(
        lcs: List[Lightcurve],
        freq_grid: np.ndarray,
        method: str,
        oversampling: int,
    ) -> np.ndarray:
        """Cross spectra of every ordered band pair, on the given frequency grid.

        Entries whose pair has no overlapping GTIs, or fewer than three retained
        bins in the overlap, are left as ``NaN``.
        """
        n_bands = len(lcs)
        matrix = np.full((n_bands, n_bands, freq_grid.size), np.nan, dtype=complex)
        for i, lc_i in enumerate(lcs):
            for j, lc_j in enumerate(lcs):
                if i == j:
                    common_gtis = lc_i.gti
                else:
                    common_gtis = cross_two_gtis(lc_i.gti, lc_j.gti)
                if np.asarray(common_gtis).size == 0:
                    continue
                mask_i = create_gti_mask(lc_i.time, common_gtis, dt=lc_i.dt)
                mask_j = create_gti_mask(lc_j.time, common_gtis, dt=lc_j.dt)
                if np.count_nonzero(mask_i) < 3 or np.count_nonzero(mask_j) < 3:
                    continue
                lc_i_common = lc_i.apply_mask(mask_i, inplace=False)
                lc_j_common = lc_j.apply_mask(mask_j, inplace=False)
                _, cross = _ls_cross(
                    lc_i_common,
                    lc_j_common,
                    freq=freq_grid,
                    method=method,
                    oversampling=oversampling,
                )
                matrix[i, j] = cross
        return matrix

    def _initialize_multiband_empty(self) -> None:
        """Set to ``None`` the attributes specific to the multiband cross spectrum."""
        self.lcs = None
        self.band_labels = None
        self.n_bands = None
        self.cross_matrix = None
        self.energy_edges = None
        self.energy_intervals = None
        self.energy = None

    def _initial_checks(
        self,
        data: Union[EventList, Iterable],
        norm: str,
        method: str,
        oversampling: int,
        min_freq: Optional[float],
        max_freq: Optional[float],
    ) -> None:
        """Check the input parameters, in the same spirit as the parent class."""
        if not isinstance(norm, str):
            raise TypeError("norm must be a string")
        if norm.lower() not in ["frac", "abs", "leahy", "none"]:
            raise ValueError("norm must be one of ['frac','abs','leahy','none']")
        if method not in ["fast", "slow"]:
            raise ValueError("method must be one of ['fast','slow']")
        if not isinstance(oversampling, int):
            raise TypeError("oversampling must be an integer")
        if min_freq is not None and min_freq < 0:
            raise ValueError("min_freq must be non-negative")
        if max_freq is not None and max_freq < 0:
            raise ValueError("max_freq must be non-negative")
        if max_freq is not None and min_freq is not None and max_freq <= min_freq:
            raise ValueError("max_freq must be greater than min_freq")
        self._check_data_type(data)

    @staticmethod
    def _check_data_type(data: Any) -> None:
        """Make sure the data are in the correct format."""
        if isinstance(data, EventList):
            return
        if isinstance(data, Iterable) and all(isinstance(lc, Lightcurve) for lc in data):
            return
        raise TypeError("data must be an EventList or an iterable of Lightcurve objects")

    def _lcs_from_input(
        self,
        data: Union[EventList, Iterable],
        dt: Optional[float],
        energy_spec: Optional[tuple],
        use_pi: bool,
        band_labels: Optional[Iterable],
    ) -> Tuple[List[Lightcurve], List[Any]]:
        """Get the light curves of the single bands and their labels."""
        if isinstance(data, EventList):
            if dt is None:
                raise ValueError("A bin time dt is required for event lists")
            if energy_spec is None:
                raise ValueError("Energy specification must be a tuple or a list")
            if data.time is None or np.size(data.time) == 0:
                raise ValueError("The event list contains no events")
            if band_labels is not None:
                simon("band_labels is ignored when data is an EventList")
            energies = _energy_spec_to_edges(energy_spec)
            lcs, band_labels = _energy_bands_to_lightcurves(data, energies, dt, use_pi=use_pi)
            self.energy_edges = energies
            self.energy_intervals = list(zip(energies[:-1], energies[1:]))
            self.energy = 0.5 * (energies[:-1] + energies[1:])
            return lcs, band_labels

        self.energy_edges = None
        self.energy_intervals = None
        self.energy = None
        lcs = list(data)
        if band_labels is None:
            band_labels = list(range(len(lcs)))
        else:
            band_labels = list(band_labels)
            if len(band_labels) != len(lcs):
                raise ValueError("band_labels must have the same length as data")
        return lcs, band_labels

    def _pooled_arrays(
        self, norm: str, lcs: List[Lightcurve]
    ) -> Tuple[int, float, Optional[float]]:
        """Return the pooled bin count, photon count, and variance."""
        n_bins = np.array([lc.n for lc in lcs])
        dts = np.array([lc.dt for lc in lcs])

        if norm in ["frac", "abs"]:
            if len(set(dts)) > 1:
                raise ValueError(f"norm='{norm}' requires all bands to share the same bin time")
            if len(set(n_bins)) > 1:
                raise ValueError(
                    f"norm='{norm}' requires all bands to have the same number of bins"
                )

        if len(set(n_bins)) > 1:
            simon(
                "The light curves have a different number of bins. The parent class"
                " methods that need a single number of bins will use the longest light curve."
            )

        counts = np.array([lc.counts.sum() for lc in lcs], dtype=float)
        if np.any(counts <= 0):
            raise ValueError("Each band must have a positive total count")
        # Keep the single-band count exact so K=1 normalization is bitwise equal
        # to LombScarglePowerspectrum instead of rounding through exp(log(N)).
        if counts.size == 1:
            nphots = float(counts[0])
        else:
            nphots = float(np.exp(np.mean(np.log(counts))))

        if all(lc.err_dist.lower() == "poisson" for lc in lcs):
            variance = None
        else:
            variances = []
            for lc in lcs:
                if lc.err_dist.lower() == "poisson":
                    variances.append(lc.meancounts)
                else:
                    variances.append(np.mean(lc.counts_err) ** 2)
            variances = np.asarray(variances)
            variance = 0.0 if np.any(variances == 0) else float(np.exp(np.mean(np.log(variances))))

        return int(np.max(n_bins)), nphots, variance

    @staticmethod
    def from_stingray_timeseries(
        ts1,
        ts2=None,
        flux_attr=None,
        error_flux_attr=None,
        segment_size=None,
        norm="none",
        power_type="all",
        silent=False,
        fullspec=False,
        use_common_mean=True,
        gti=None,
        channels_overlap=False,
        flux_attrs=None,
        error_flux_attrs=None,
        band_labels=None,
        method="fast",
        min_freq=None,
        max_freq=None,
        df=None,
        oversampling=5,
        skip_checks=False,
    ):
        """Build a multiband spectrum from a :class:`stingray.StingrayTimeseries`.

        Each band is one array attribute of ``ts1``. All bands share the time
        stamps, the GTIs and the time resolution of the input, so they are
        synchronous; for asynchronous bands, pass a list of light curves to the
        constructor instead.

        The first parameters are those of
        :meth:`stingray.crossspectrum.Crossspectrum.from_stingray_timeseries`,
        kept so that this loader can replace it: ``ts1`` is the input time
        series, and the rest must be left at their defaults. ``ts2``,
        ``ts1``'s single ``flux_attr`` and the averaging options of that loader
        have no multiband meaning, so passing them raises a ``TypeError``
        instead of building a spectrum from the wrong data.

        Parameters
        ----------
        ts1 : :class:`stingray.StingrayTimeseries`
            The time series with one array attribute per band.

        Other Parameters
        ----------------
        flux_attrs : str or iterable of str
            The attribute holding one band, or one attribute name per band.

        error_flux_attrs : str, iterable of str or ``None``, optional
            The attributes holding the uncertainties, one entry per band.
            Entries can be ``None`` for bands without uncertainties, which are
            then treated as Poisson data.

        band_labels : iterable of str, optional, default ``None``
            The labels of the bands. Defaults to ``flux_attrs``.

        gti : ``[[gti0_0, gti0_1], ...]``, optional, default ``None``
            Good time intervals to use instead of the ones in ``ts1``.

        norm, method, min_freq, max_freq, df, oversampling, skip_checks
            As in the class constructor.

        Returns
        -------
        spectrum : :class:`MultibandLombScargleCrossspectrum`
            The multiband spectrum of the input time series.

        Examples
        --------
        >>> import numpy as np
        >>> from stingray import StingrayTimeseries
        >>> from stingray.multiband_lombscargle import MultibandLombScargleCrossspectrum
        >>> time = np.arange(1000) * 0.1
        >>> ts = StingrayTimeseries(
        ...     time,
        ...     array_attrs=dict(
        ...         band0=10 + 5 * np.sin(2 * np.pi * 0.3 * time),
        ...         band1=10 + 5 * np.cos(2 * np.pi * 0.3 * time),
        ...     ),
        ...     dt=0.1,
        ... )
        >>> mbc = MultibandLombScargleCrossspectrum.from_stingray_timeseries(
        ...     ts, flux_attrs=["band0", "band1"]
        ... )
        >>> mbc.n_bands
        2
        >>> mbc.band_labels
        ['band0', 'band1']
        """
        _reject_single_band_only_args(
            ts2,
            flux_attr,
            error_flux_attr,
            segment_size,
            power_type,
            silent,
            fullspec,
            use_common_mean,
            channels_overlap,
        )
        return _multiband_from_stingray_timeseries(
            MultibandLombScargleCrossspectrum,
            ts1,
            flux_attrs,
            error_flux_attrs=error_flux_attrs,
            band_labels=band_labels,
            norm=norm,
            gti=gti,
            method=method,
            min_freq=min_freq,
            max_freq=max_freq,
            df=df,
            oversampling=oversampling,
            skip_checks=skip_checks,
        )

    def lag_spectrum(self, reference_band: int = 0) -> Tuple[np.ndarray, np.ndarray, None]:
        r"""Calculate the lag spectrum: the time lag of each band with respect to a
        reference band.

        The lag is calculated from the phase difference between each band's
        Lomb-Scargle Fourier transform and the reference band's transform.

        At each frequency, the lag for band ``k`` is

        .. math::

            \tau_k(f) = \frac{\arg(F_k(f) F_{\rm ref}(f)^*)}{2\pi f}.

        The phase difference is ``arg(F_k * conj(F_ref))``; this ordering sets
        the sign of the returned lag. It is the phase of the cross-spectral
        matrix entry for that pair, calculated on the intersection of the two
        bands' GTIs. A pair without overlapping GTIs, or with fewer than three
        retained bins in the overlap, has no such entry; this method then raises
        ``ValueError``.

        Parameters
        ----------
        reference_band: int, optional, default ``0``
            The index of the reference band, in the order of ``band_labels``.

        Returns
        -------
        freq: numpy.ndarray
            The array of frequencies.

        lag: numpy.ndarray, shape ``(n_bands, len(freq))``
            The time lag of each band with respect to the reference band. The
            row of the reference band is zero.

        lag_err: ``None``
            No uncertainty is estimated for the returned lags.
        """
        if (
            self.lcs is None
            or self.band_labels is None
            or self.n_bands is None
            or self.freq is None
            or self.cross_matrix is None
        ):
            raise ValueError("Cannot calculate lags from an empty multiband periodogram")

        lcs = self.lcs
        band_labels = self.band_labels
        n_bands = self.n_bands
        freq_grid = self.freq
        cross_matrix = self.cross_matrix

        if not isinstance(reference_band, (int, np.integer)) or isinstance(reference_band, bool):
            raise ValueError(
                "reference_band must be an index into the bands, 0 <= reference_band < n_bands"
            )
        if not 0 <= reference_band < n_bands:
            raise ValueError(
                "reference_band must be an index into the bands, 0 <= reference_band < n_bands"
            )

        lags = np.zeros((n_bands, freq_grid.size))
        ref_lc = lcs[reference_band]
        for i, lc in enumerate(lcs):
            if i == reference_band:
                continue
            cross = cross_matrix[i, reference_band]
            if np.any(~np.isfinite(cross)):
                common_gtis = cross_two_gtis(lc.gti, ref_lc.gti)
                if np.asarray(common_gtis).size == 0:
                    raise ValueError(
                        f"Band {band_labels[i]!r} and reference band "
                        f"{band_labels[reference_band]!r} have no overlapping GTIs"
                    )
                raise ValueError(
                    f"Band {band_labels[i]!r} and reference band "
                    f"{band_labels[reference_band]!r} need at least 3 bins "
                    "in overlapping GTIs to estimate a lag"
                )
            lags[i] = np.angle(cross) / (2 * np.pi * freq_grid)
        return freq_grid, lags, None

    def phase_lag(self):
        """Not applicable for multiband data. Use :meth:`lag_spectrum` instead."""
        raise AttributeError(
            "Object has no attribute named 'phase_lag' !"
            " Not applicable for multiband data. Use lag_spectrum instead"
        )

    def time_lag(self):
        """Not applicable for multiband data. Use :meth:`lag_spectrum` instead."""
        raise AttributeError(
            "Object has no attribute named 'time_lag' !"
            " Not applicable for multiband data. Use lag_spectrum instead"
        )

    def coherence(self):
        """Not applicable for the multiband cross spectrum."""
        raise AttributeError(
            "Object has no attribute named 'coherence' !"
            " Not applicable for the multiband cross spectrum"
        )

    def rebin(self, *args, **kwargs):
        """Not applicable for the multiband cross spectrum."""
        raise AttributeError(
            "Object has no attribute named 'rebin' !"
            " Not applicable for the multiband cross spectrum"
        )

    def rebin_log(self, *args, **kwargs):
        """Not applicable for the multiband cross spectrum."""
        raise AttributeError(
            "Object has no attribute named 'rebin_log' !"
            " Not applicable for the multiband cross spectrum"
        )

    def compute_rms(self, *args, **kwargs):
        """Not applicable for the multiband cross spectrum.

        Use :class:`MultibandLombScarglePowerspectrum`, which combines the bands
        into a single power spectrum.
        """
        raise AttributeError(
            "Object has no attribute named 'compute_rms' ! Not applicable for the"
            " multiband cross spectrum. Use MultibandLombScarglePowerspectrum instead"
        )


class MultibandLombScarglePowerspectrum(MultibandLombScargleCrossspectrum):
    r"""Multiband Lomb-Scargle periodogram.

    Independently calculate each band's Lomb-Scargle periodogram and combine
    the unnormalized powers using the score

    .. math::

        S_k = \sum_f |P_k(f)|^2, \quad
        w_k = \frac{S_k}{\sum_j S_j}, \quad
        P_{\rm un}(f) = \sum_k w_k P_{k,\rm un}(f).

    Here ``P_k`` is the unnormalized power in band ``k``. The scores and
    weights are calculated by ``power_sumsq`` and ``band_weights`` in
    ``__init__``; the weighted sum is accumulated into ``unnorm_power``. The
    absolute square ensures real scores for the complex-typed arrays returned
    by the existing single-band class. ``normalize_periodograms`` then applies
    the requested Stingray normalization.

    GTIs are applied before choosing the common frequency grid and calculating
    powers. The periodogram uses that shared grid while allowing asynchronous
    GTIs across bands.

    Astropy's ``fast`` implementation uses this sum-of-squared-powers weighting
    structure [5]_, but on normalized single-band powers. Here it is applied to
    unnormalized Stingray powers, so the weights do not depend on ``norm`` and
    the statistic differs from Astropy's. This is a heuristic, not the analytic
    weighting in VanderPlas & Ivezić [4]_ or inverse-variance weighting; bands
    with larger total power may receive more weight. If all scores are zero,
    equal weights produce a zero spectrum.

    The powers are combined incoherently, so relative phase does not affect the
    detection statistic. Sensitivity depends on signals, noise, and weights; no
    universal ``sqrt(K)`` gain is implied. The regularized joint-fit statistic
    [4]_ and Astropy's ``flexible`` method are not implemented.


    Parameters
    ----------
    data: :class:`stingray.events.EventList` or iterable of :class:`stingray.lightcurve.Lightcurve`
        The dataset for the bands of interest. If an :class:`EventList`, the
        bands are energy bands, selected with ``energy_spec``. If an iterable of
        light curves, each element is one band (for example, different
        instruments or observations).

    Other Parameters
    ----------------
    band_labels: iterable of str, optional, default ``None``
        The labels of the bands, matched by index. Only used when ``data`` is an
        iterable of light curves, in which case the labels are arbitrary. When
        ``data`` is an :class:`EventList`, the bands are labelled by their
        energy range instead, and this parameter is ignored.

    norm: {``frac``, ``abs``, ``leahy``, ``none``}, string, optional, default ``frac``
        The normalization of the power spectrum.

    method: {``fast``, ``slow``}, string, optional, default ``fast``
        The method to be used by the Lomb-Scargle Fourier Transformation
        function, forwarded to the per-band :class:`LombScarglePowerspectrum`.
        ``fast`` uses the optimized Press and Rybicki O(n*log(n)) algorithm,
        while ``slow`` uses the original O(n^2) algorithm.

    dt: float
        The time resolution of the light curve. Only needed when constructing
        light curves in the case where ``data`` is an :class:`EventList`.

    energy_spec: tuple ``(elow, ehigh, nbins, "lin"|"log")`` or list of edges
        The energy specification of the bands. A tuple is decoded by
        :func:`stingray.varenergyspectrum._decode_energy_specification`; a list
        or array is used as explicit, possibly non-uniform, band edges. Only
        used when ``data`` is an :class:`EventList`.

    use_pi: bool, default ``False``
        Use channel instead of energy in the energy filter. Only used when
        ``data`` is an :class:`EventList`.

    skip_checks: bool
        Skip initial checks, for speed or other reasons (you need to trust your
        inputs!)

    min_freq : float
        Minimum frequency to take the Lomb-Scargle Fourier Transform

    max_freq: float
        Maximum frequency to take the Lomb-Scargle Fourier Transform

    df : float
        The frequency resolution of the final periodogram. Defaults to 1 / length.

    oversampling : float, optional, default: 5
        Interpolation Oversampling Factor (for the fast algorithm)

    Attributes
    ----------
    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples.

    power: numpy.ndarray
        The array of normalized powers.

    power_err: numpy.ndarray
        Always ``None``: no error is defined for the weighted average.

    unnorm_power: numpy.ndarray
        The array of unnormalized powers, before the weighted average.

    band_powers: numpy.ndarray, shape ``(n_bands, len(freq))``
        The unnormalized powers of the single bands.

    band_weights: numpy.ndarray, shape ``(n_bands,)``
        The weights used for the weighted average. They are proportional to
        ``sum_f abs(band_powers[k])**2``, and their sum is 1.

    power_sumsq: numpy.ndarray, shape ``(n_bands,)``
        The numerator of the weights: the sum of the squared absolute values of
        the per-band unnormalized powers. This is the quantity called
        ``chi2_0`` in astropy's implementation, a name we avoid because these
        are not chi-squared values.

    n_bands: int
        The number of bands.

    band_labels: list
        The labels of the bands, in the order they are returned by the
        ``band_*`` attributes.

    energy_edges: numpy.ndarray or ``None``
        The edges of the energy bands, if ``data`` is an :class:`EventList`.

    energy_intervals: list of tuples or ``None``
        The lower and upper edge of each energy band, in the same order as
        ``band_labels``.

    energy: numpy.ndarray or ``None``
        The centers of the energy bands.

    lcs: list of :class:`stingray.lightcurve.Lightcurve`
        The light curves of the single bands.

    df: float
        The frequency resolution.

    m: int
        The number of averaged powers in each bin. Always 1.

    n: int
        The maximum number of bins among the input light curves. Fractional
        and absolute normalization require all bands to have the same bin
        count.

    nphots: float
        The geometric mean of the number of photons in each light curve.

        If the per-band totals are ``N_k``, this is

        .. math::

            n_{\rm ph} = \exp\left(\frac{1}{K}\sum_k \ln N_k\right),


    dt: float
        The minimum time resolution of the light curves.

    norm: str
        The normalization of the power spectrum.

    method: str
        The method used for the Lomb-Scargle Fourier Transformation.

    Examples
    --------
    >>> import numpy as np
    >>> from stingray import Lightcurve
    >>> from stingray.multiband_lombscargle import MultibandLombScarglePowerspectrum
    >>> time = np.sort(np.random.RandomState(20150907).uniform(0, 100, 500))
    >>> freq_true = 0.3
    >>> lcs = [
    ...     Lightcurve(
    ...         time,
    ...         10 + 5 * np.sin(2 * np.pi * freq_true * time),
    ...         dt=0.1,
    ...         skip_checks=True,
    ...     )
    ...     for _ in range(3)
    ... ]
    >>> mb = MultibandLombScarglePowerspectrum(lcs, norm="leahy")
    >>> mb.n_bands
    3

    References
    ----------
    .. [1] Lomb, N. R. “Least-squares frequency analysis of unequally spaced
       data.” *Ap&SS* 39, 447–462 (1976).
    .. [2] Scargle, J. D. “Studies in astronomical time series analysis. II.
       Statistical aspects of spectral analysis of unevenly spaced data.”
       *ApJ* 263, 835–853 (1982).
    .. [3] Press, W. H. & Rybicki, G. B. “Fast algorithm for spectral analysis
       of unevenly sampled data.” *ApJ* 338, 277 (1989).
    .. [4] VanderPlas, J. & Ivezić, Ž. “Periodograms for Multiband Astronomical
       Time Series.” *ApJ* 812(1), 18 (2015).
       https://arxiv.org/abs/1502.01344.
    .. [5] Astropy, “Lomb-Scargle Periodograms for Multiband Data,”
       https://docs.astropy.org/en/stable/timeseries/lombscarglemb.html.
       Source: ``lombscargle_multiband/implementations/mbfast_impl.py`` and
       ``lombscargle/implementations/utils.py`` (``trig_sum``), in
       https://github.com/astropy/astropy/tree/main/astropy/timeseries/periodograms.
    """

    main_array_attr = "freq"
    type = "powerspectrum"

    freq: Optional[np.ndarray]
    power: Optional[np.ndarray]
    unnorm_power: Optional[np.ndarray]
    cross_matrix: Optional[np.ndarray]
    df: Optional[float]
    dt: Optional[float]
    n: Optional[int]
    nphots: Optional[float]
    lcs: Optional[List[Lightcurve]]
    band_labels: Optional[List[Any]]
    n_bands: Optional[int]
    energy_edges: Optional[np.ndarray]
    band_powers: Optional[np.ndarray]
    band_weights: Optional[np.ndarray]
    power_sumsq: Optional[np.ndarray]

    def __init__(
        self,
        data: Optional[Union[EventList, Iterable]] = None,
        band_labels: Optional[Iterable] = None,
        norm: str = "frac",
        method: str = "fast",
        dt: Optional[float] = None,
        energy_spec: Optional[tuple] = None,
        use_pi: bool = False,
        min_freq: Optional[float] = None,
        max_freq: Optional[float] = None,
        df: Optional[float] = None,
        oversampling: int = 5,
        skip_checks: bool = False,
    ):
        super().__init__(
            data,
            band_labels=band_labels,
            norm=norm,
            method=method,
            dt=dt,
            energy_spec=energy_spec,
            use_pi=use_pi,
            min_freq=min_freq,
            max_freq=max_freq,
            df=df,
            oversampling=oversampling,
            skip_checks=skip_checks,
        )
        if data is None:
            return

        # Match the parent-class behavior for the normalization, then combine
        # the unnormalized diagonal powers and normalize the result again.
        norm = self.norm
        cross_matrix = self.cross_matrix
        n_bands = self.n_bands
        n_bins = self.n
        nphots = self.nphots
        variance = self.variance
        if cross_matrix is None or n_bands is None or n_bins is None or nphots is None:
            raise ValueError("Cannot build a multiband periodogram from an empty object")

        # The diagonal of the cross-spectral matrix holds the single-band
        # unnormalized powers, the same values the per-band Lomb-Scargle
        # periodograms would return on this frequency grid.
        band_powers = np.stack([cross_matrix[i, i] for i in range(n_bands)])
        power_sumsq = np.array([np.sum(np.abs(p) ** 2) for p in band_powers])
        total_power_sumsq = np.sum(power_sumsq)
        if total_power_sumsq == 0:
            # If every band is identically zero, any weights give the same
            # zero spectrum; choose the symmetric weights summing to one.
            band_weights = np.full(n_bands, 1.0 / n_bands)
        else:
            band_weights = power_sumsq / total_power_sumsq

        unnorm_power = band_weights[0] * band_powers[0]
        for weight, power in zip(band_weights[1:], band_powers[1:]):
            unnorm_power += weight * power

        self.norm = norm
        self.band_powers = band_powers
        self.power_sumsq = power_sumsq
        self.band_weights = band_weights
        self.unnorm_power = unnorm_power
        self.power = normalize_periodograms(
            unnorm_power,
            self.dt,
            n_bins,
            nphots / n_bins,
            n_ph=nphots,
            variance=variance,
            norm=norm,
            power_type="all",
        )

    @staticmethod
    def from_stingray_timeseries(
        ts1,
        ts2=None,
        flux_attr=None,
        error_flux_attr=None,
        segment_size=None,
        norm="none",
        power_type="all",
        silent=False,
        fullspec=False,
        use_common_mean=True,
        gti=None,
        channels_overlap=False,
        flux_attrs=None,
        error_flux_attrs=None,
        band_labels=None,
        method="fast",
        min_freq=None,
        max_freq=None,
        df=None,
        oversampling=5,
        skip_checks=False,
    ):
        """Build a multiband periodogram from a :class:`stingray.StingrayTimeseries`.

        Same as
        :meth:`MultibandLombScargleCrossspectrum.from_stingray_timeseries`,
        returning a periodogram. The first parameters are kept for compatibility
        with :meth:`stingray.crossspectrum.Crossspectrum.from_stingray_timeseries`
        and must be left at their defaults; the bands are selected with
        ``flux_attrs``.

        Examples
        --------
        >>> import numpy as np
        >>> from stingray import StingrayTimeseries
        >>> from stingray.multiband_lombscargle import MultibandLombScarglePowerspectrum
        >>> time = np.arange(1000) * 0.1
        >>> ts = StingrayTimeseries(
        ...     time,
        ...     array_attrs=dict(
        ...         band0=10 + 5 * np.sin(2 * np.pi * 0.3 * time),
        ...         band1=10 + 5 * np.cos(2 * np.pi * 0.3 * time),
        ...     ),
        ...     dt=0.1,
        ... )
        >>> mbp = MultibandLombScarglePowerspectrum.from_stingray_timeseries(
        ...     ts, flux_attrs=["band0", "band1"], norm="leahy"
        ... )
        >>> mbp.n_bands
        2
        """
        _reject_single_band_only_args(
            ts2,
            flux_attr,
            error_flux_attr,
            segment_size,
            power_type,
            silent,
            fullspec,
            use_common_mean,
            channels_overlap,
        )
        return _multiband_from_stingray_timeseries(
            MultibandLombScarglePowerspectrum,
            ts1,
            flux_attrs,
            error_flux_attrs=error_flux_attrs,
            band_labels=band_labels,
            norm=norm,
            gti=gti,
            method=method,
            min_freq=min_freq,
            max_freq=max_freq,
            df=df,
            oversampling=oversampling,
            skip_checks=skip_checks,
        )

    def _initialize_multiband_empty(self) -> None:
        """Set to ``None`` the attributes specific to the multiband periodogram."""
        super()._initialize_multiband_empty()
        self.band_powers = None
        self.band_weights = None
        self.power_sumsq = None

    def to_norm(self, norm, inplace=False):
        """Convert the periodogram to a different normalization.

        Overridden with respect to the parent class because, if the bands have
        a different number of bins, the normalization to ``frac`` or ``abs`` is
        not well defined.
        """
        norm = norm.lower() if isinstance(norm, str) else norm
        if (
            norm in ["frac", "abs"]
            and self.lcs is not None
            and (len(set(lc.dt for lc in self.lcs)) > 1 or len(set(lc.n for lc in self.lcs)) > 1)
        ):
            raise ValueError(
                f"Cannot convert to norm='{norm}' when the bands have different binning."
            )
        return super().to_norm(norm, inplace=inplace)

    def compute_rms(self, min_freq, max_freq, poisson_noise_level=None):
        """Compute the fractional rms amplitude between two frequencies.

        This delegates to the single-band Lomb-Scargle implementation, applied
        to the combined powers of this multiband periodogram.
        """
        return LombScargleCrossspectrum.compute_rms(
            self, min_freq, max_freq, poisson_noise_level=poisson_noise_level
        )

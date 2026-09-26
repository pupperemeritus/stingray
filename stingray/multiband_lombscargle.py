from collections.abc import Iterable
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from .events import EventList
from .fourier import normalize_periodograms
from .gti import create_gti_mask, cross_two_gtis
from .lightcurve import Lightcurve
from .lombscargle import LombScarglePowerspectrum, _autofrequency, _ls_cross
from .utils import simon
from .varenergyspectrum import _decode_energy_specification

__all__ = ["MultibandLombScarglePowerspectrum"]


class MultibandLombScarglePowerspectrum(LombScarglePowerspectrum):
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

    energy_spec: tuple ``(elow, ehigh, nbins, "lin"|"log")``
        The energy specification of the bands. Only used when ``data`` is an
        :class:`EventList`. It gets parsed by
        :func:`stingray.varenergyspectrum._decode_energy_specification`.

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

        band_powers = []
        for lc in lcs:
            band = LombScarglePowerspectrum(
                lc,
                norm="none",
                power_type="all",
                dt=lc.dt,
                min_freq=min_freq_eff,
                max_freq=max_freq_eff,
                df=df_eff,
                method=method,
                oversampling=oversampling,
            )
            if band.freq is None:
                raise ValueError("A per-band Lomb-Scargle periodogram has no frequency grid")
            if not np.allclose(band.freq, freq_grid):
                raise ValueError(
                    "The frequency grids of the single bands are not the same."
                    " Check min_freq, max_freq, and df."
                )
            if band.unnorm_power is None:
                raise ValueError("A per-band Lomb-Scargle periodogram has no powers")
            band_powers.append(band.unnorm_power)

        band_powers = np.asarray(band_powers)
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
        self.err_dist = (
            "poisson" if all(lc.err_dist.lower() == "poisson" for lc in lcs) else "gauss"
        )
        self.norm = norm
        self.df = freq_grid[1] - freq_grid[0] if freq_grid.size > 1 else df_eff
        self.band_powers = band_powers
        self.power_sumsq = power_sumsq
        self.band_weights = band_weights
        self.unnorm_power = unnorm_power
        self.power = normalize_periodograms(
            unnorm_power,
            dt_common,
            n_bins,
            nphots / n_bins,
            n_ph=nphots,
            variance=variance,
            norm=norm,
            power_type="all",
        )

    def _initialize_multiband_empty(self) -> None:
        """Set to ``None`` the attributes specific to the multiband periodogram."""
        self.lcs = None
        self.band_labels = None
        self.n_bands = None
        self.band_powers = None
        self.band_weights = None
        self.power_sumsq = None
        self.energy_edges = None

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
            energy_values = getattr(data, "pi", None) if use_pi else data.energy
            if energy_values is None:
                channel = "PI channels" if use_pi else "energy values"
                raise ValueError(f"The event list has no {channel}")
            if band_labels is not None:
                simon("band_labels is ignored when data is an EventList")
            energies = np.asarray(_decode_energy_specification(energy_spec))
            lcs = []
            band_labels = []
            for elow, ehigh in zip(energies[:-1], energies[1:]):
                events = data.filter_energy_range([elow, ehigh], use_pi=use_pi)
                if events.time is None or np.size(events.time) == 0:
                    raise ValueError(f"Energy band [{elow:g}, {ehigh:g}) contains no events")
                lcs.append(events.to_lc(dt))
                band_labels.append(f"{elow:g}-{ehigh:g}")
            self.energy_edges = energies
            return lcs, band_labels

        self.energy_edges = None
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

    def lag_spectrum(
        self, reference_band: int = 0, method: str = "fast"
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        r"""Calculate the lag spectrum: the time lag of each band with respect to a
        reference band.

        The lag is calculated from the phase difference between each band's
        Lomb-Scargle Fourier transform and the reference band's transform.

        At each frequency, the lag for band ``k`` is

        .. math::

            \tau_k(f) = \frac{\arg(F_k(f) F_{\rm ref}(f)^*)}{2\pi f}.

        The phase difference is ``arg(F_k * conj(F_ref))``; this ordering sets
        the sign of the returned lag.

        The transform uses only bins inside the intersection of the reference
        GTIs and each band's GTIs. Each pair needs at least three retained bins
        in that overlap; otherwise this method raises ``ValueError``.

        Parameters
        ----------
        reference_band: int, optional, default ``0``
            The index of the reference band, in the order of ``band_labels``.

        method: {``fast``, ``slow``}, string, optional, default ``fast``
            The method to be used by the Lomb-Scargle Fourier Transformation
            function. Note that the method used for the periodogram itself does
            not matter here, since the transforms are recalculated.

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
            or self.oversampling is None
        ):
            raise ValueError("Cannot calculate lags from an empty multiband periodogram")

        lcs = self.lcs
        band_labels = self.band_labels
        n_bands = self.n_bands
        freq_grid = self.freq
        oversampling = self.oversampling

        if not isinstance(reference_band, (int, np.integer)) or isinstance(reference_band, bool):
            raise ValueError(
                "reference_band must be an index into the bands, 0 <= reference_band < n_bands"
            )
        if not 0 <= reference_band < n_bands:
            raise ValueError(
                "reference_band must be an index into the bands, 0 <= reference_band < n_bands"
            )
        if method not in ["fast", "slow"]:
            raise ValueError("method must be one of ['fast','slow']")

        lags = np.zeros((n_bands, freq_grid.size))
        ref_lc = lcs[reference_band]
        for i, lc in enumerate(lcs):
            if i == reference_band:
                continue
            common_gtis = cross_two_gtis(lc.gti, ref_lc.gti)
            if common_gtis.size == 0:
                raise ValueError(
                    f"Band {band_labels[i]!r} and reference band "
                    f"{band_labels[reference_band]!r} have no overlapping GTIs"
                )

            lc_mask = create_gti_mask(lc.time, common_gtis, dt=lc.dt)
            ref_mask = create_gti_mask(ref_lc.time, common_gtis, dt=ref_lc.dt)
            if np.count_nonzero(lc_mask) < 3 or np.count_nonzero(ref_mask) < 3:
                raise ValueError(
                    f"Band {band_labels[i]!r} and reference band "
                    f"{band_labels[reference_band]!r} need at least 3 bins "
                    "in overlapping GTIs to estimate a lag"
                )

            lc_common = lc.apply_mask(lc_mask, inplace=False)
            ref_common = ref_lc.apply_mask(ref_mask, inplace=False)
            freq, cross = _ls_cross(
                lc_common,
                ref_common,
                freq=freq_grid,
                method=method,
                oversampling=oversampling,
            )
            phase = np.angle(cross)
            lags[i] = phase / (2 * np.pi * freq)
        return freq_grid, lags, None

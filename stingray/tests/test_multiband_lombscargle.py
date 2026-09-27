import numpy as np
import pytest
from typing import Any, Optional, TypeVar, cast


from stingray.events import EventList
from stingray.base import StingrayTimeseries
from stingray.lightcurve import Lightcurve
from stingray.lombscargle import LombScargleCrossspectrum, LombScarglePowerspectrum
from stingray.multiband_lombscargle import (
    MultibandLombScargleCrossspectrum,
    MultibandLombScarglePowerspectrum,
)

rng = np.random.RandomState(20150907)
T = TypeVar("T")


def _required(value: Optional[T]) -> T:
    assert value is not None
    return value


class TestMultibandLombScarglePowerspectrum:
    @classmethod
    def setup_class(cls):
        cls.dt = 0.1
        cls.time = np.arange(1000) * cls.dt
        cls.freq_true = 0.237
        cls.lcs = [
            Lightcurve(
                cls.time,
                rng.poisson(20 + amplitude * np.sin(2 * np.pi * cls.freq_true * cls.time + phase)),
                dt=cls.dt,
            )
            for amplitude, phase in [(3, 0), (6, 0.4), (2, 0.8)]
        ]

    @pytest.mark.parametrize("norm", ["none", "leahy", "frac"])
    @pytest.mark.parametrize(
        "method",
        ["fast", pytest.param("slow", marks=pytest.mark.slow)],
    )
    def test_single_band_equals_lombscargle(self, norm, method):
        mb = MultibandLombScarglePowerspectrum([self.lcs[0]], norm=norm, method=method)
        ls = LombScarglePowerspectrum(self.lcs[0], norm=norm, method=method)

        assert np.array_equal(_required(mb.power), _required(ls.power))
        assert np.array_equal(_required(mb.unnorm_power), _required(ls.unnorm_power))

    def test_constant_single_band_equals_lombscargle(self):
        lc = Lightcurve(self.time, np.full(self.time.size, 10), dt=self.dt)
        mb = MultibandLombScarglePowerspectrum([lc], norm="leahy")
        ls = LombScarglePowerspectrum(lc, norm="leahy")

        assert np.array_equal(_required(mb.power), _required(ls.power))
        assert np.array_equal(_required(mb.unnorm_power), _required(ls.unnorm_power))
        assert np.allclose(_required(mb.band_weights), [1])

    @pytest.mark.parametrize("norm", ["frac", "leahy"])
    def test_single_band_with_gtis_matches_lombscargle(self, norm):
        time = np.arange(1000) * self.dt
        gtis = np.array([[10.0, 30.0], [50.0, 90.0]])
        good = ((time >= gtis[0, 0]) & (time < gtis[0, 1])) | (
            (time >= gtis[1, 0]) & (time < gtis[1, 1])
        )
        counts = np.where(
            good,
            rng.poisson(20 + 4 * np.sin(2 * np.pi * 0.237 * time)),
            1000,
        )
        errors = np.where(good, 1.0, 100.0)
        lc = Lightcurve(time, counts, err=errors, err_dist="gauss", dt=self.dt, gti=gtis)
        mb = MultibandLombScarglePowerspectrum([lc], norm=norm)
        ls = LombScarglePowerspectrum(lc, norm=norm)

        assert np.array_equal(_required(mb.freq), _required(ls.freq))
        assert np.array_equal(_required(mb.power), _required(ls.power))
        assert np.array_equal(_required(mb.unnorm_power), _required(ls.unnorm_power))
        assert mb.n == ls.n
        assert mb.nphots == ls.nphots

    def test_gtis_reject_empty_and_too_short_bands(self):
        time = np.arange(10) * 0.1 + 0.05
        counts = np.full(time.size, 10.0)
        cases = [
            ([[0.01, 0.04]], "has no bins inside its GTIs"),
            ([[0.0, 0.2]], "needs at least 3 distinct bins"),
        ]
        for gti, message in cases:
            lc = Lightcurve(time, counts, dt=0.1, gti=gti, skip_checks=True)
            with pytest.raises(ValueError, match=message):
                MultibandLombScarglePowerspectrum([lc], norm="none")

    def test_weights_match_formula(self):
        mb = MultibandLombScarglePowerspectrum(self.lcs, norm="none")
        band_powers = _required(mb.band_powers)
        power_sumsq = np.sum(np.abs(band_powers) ** 2, axis=1)
        weights = power_sumsq / np.sum(power_sumsq)
        expected_power = np.sum(weights[:, np.newaxis] * band_powers, axis=0)

        assert np.allclose(_required(mb.power_sumsq), power_sumsq)
        assert np.allclose(_required(mb.band_weights), weights)
        assert np.isclose(np.sum(_required(mb.band_weights)), 1)
        assert np.allclose(_required(mb.unnorm_power), expected_power)

    def test_recovers_known_frequency(self):
        mb = MultibandLombScarglePowerspectrum(self.lcs, norm="leahy")
        freq = _required(mb.freq)
        power = _required(mb.power)
        df = _required(mb.df)
        peak_freq = freq[np.argmax(power)]

        assert abs(peak_freq - self.freq_true) <= df

    def test_energy_spec_construction_matches_lightcurve_input(self):
        n_events = 4000
        times = np.sort(rng.uniform(0, 100, n_events))
        energy_bins = rng.randint(0, 4, n_events)
        energies = 1.0 + energy_bins
        events = EventList(time=times, energy=energies, gti=[[10, 40], [60, 90]])
        energy_spec = (0.5, 4.5, 4, "lin")

        mb_events = MultibandLombScarglePowerspectrum(
            events, dt=self.dt, energy_spec=energy_spec, norm="leahy"
        )
        edges = np.linspace(0.5, 4.5, 5)
        lcs = [
            events.filter_energy_range([low, high]).to_lc(self.dt)
            for low, high in zip(edges[:-1], edges[1:])
        ]
        mb_lcs = MultibandLombScarglePowerspectrum(lcs, norm="leahy")

        assert _required(mb_events.n_bands) == 4
        assert np.array_equal(_required(mb_events.energy_edges), edges)
        assert np.allclose(_required(mb_events.freq), _required(mb_lcs.freq))
        assert np.allclose(_required(mb_events.power), _required(mb_lcs.power))

    def test_energy_spec_as_edge_list(self):
        n_events = 4000
        times = np.sort(rng.uniform(0, 100, n_events))
        energies = 1.0 + rng.randint(0, 4, n_events)
        events = EventList(time=times, energy=energies, gti=[[10, 40], [60, 90]])
        edges = np.array([0.5, 1.5, 3.5, 4.5])

        mb_edges = MultibandLombScarglePowerspectrum(
            events, dt=self.dt, energy_spec=list(edges), norm="leahy"
        )
        lcs = [
            events.filter_energy_range([low, high]).to_lc(self.dt)
            for low, high in zip(edges[:-1], edges[1:])
        ]
        mb_lcs = MultibandLombScarglePowerspectrum(lcs, norm="leahy")

        assert np.array_equal(_required(mb_edges.energy_edges), edges)
        assert np.allclose(_required(mb_edges.energy_intervals), list(zip(edges[:-1], edges[1:])))
        assert np.allclose(_required(mb_edges.energy), 0.5 * (edges[:-1] + edges[1:]))
        assert _required(mb_edges.n_bands) == 3
        assert np.allclose(_required(mb_edges.power), _required(mb_lcs.power))

    def test_energy_spec_edge_list_validation(self):
        events = EventList(time=np.arange(10.0), energy=np.ones(10))
        with pytest.raises(ValueError, match="at least two edges"):
            MultibandLombScarglePowerspectrum(events, dt=1, energy_spec=[1.0])
        with pytest.raises(ValueError, match="strictly increasing"):
            MultibandLombScarglePowerspectrum(events, dt=1, energy_spec=[1.0, 2.0, 1.5])

    def test_lightcurve_input_has_no_energy_attributes(self):
        mb = MultibandLombScarglePowerspectrum(self.lcs, norm="leahy")

        assert mb.energy_edges is None
        assert mb.energy_intervals is None
        assert mb.energy is None

    def test_lag_spectrum_recovers_known_delay(self):
        time = np.arange(2000) * 0.05
        freq_true = 0.5
        delay = 0.1
        lc_ref = Lightcurve(time, 20 + 5 * np.sin(2 * np.pi * freq_true * time), dt=0.05)
        lc_delayed = Lightcurve(
            time,
            20 + 5 * np.sin(2 * np.pi * freq_true * (time - delay)),
            dt=0.05,
        )
        mb = MultibandLombScarglePowerspectrum([lc_ref, lc_delayed], norm="none")
        freq, lag, lag_err = mb.lag_spectrum(reference_band=0)
        peak = np.argmin(np.abs(freq - freq_true))

        # The cross-spectrum phase convention in the LS implementation returns
        # a positive lag for this delayed signal.
        assert np.isclose(lag[1, peak], delay, atol=0.01)
        assert np.allclose(lag[0], 0)
        assert lag_err is None

    def test_lag_spectrum_uses_gtis(self):
        time = np.arange(2000) * 0.05
        freq_true = 0.5
        delay = 0.1
        gtis = np.array([[10.0, 30.0], [50.0, 90.0]])
        good = ((time >= gtis[0, 0]) & (time < gtis[0, 1])) | (
            (time >= gtis[1, 0]) & (time < gtis[1, 1])
        )
        ref_counts = np.where(
            good,
            20 + 5 * np.sin(2 * np.pi * freq_true * time),
            1000 + 100 * np.sin(2 * np.pi * 0.37 * time),
        )
        delayed_counts = np.where(
            good,
            20 + 5 * np.sin(2 * np.pi * freq_true * (time - delay)),
            2000 + 50 * np.cos(2 * np.pi * 0.23 * time),
        )
        lc_ref = Lightcurve(time, ref_counts, dt=0.05, gti=gtis)
        lc_delayed = Lightcurve(time, delayed_counts, dt=0.05, gti=gtis)

        mb = MultibandLombScarglePowerspectrum([lc_ref, lc_delayed], norm="none")
        freq, lag, _ = mb.lag_spectrum(reference_band=0)
        cs = LombScargleCrossspectrum(lc_delayed, lc_ref, norm="none")
        peak = np.argmin(np.abs(freq - freq_true))

        assert np.array_equal(freq, _required(cs.freq))
        assert np.allclose(lag[1], cs.time_lag())
        assert np.isclose(lag[1, peak], delay, atol=0.02)

    def test_lag_spectrum_rejects_nonoverlapping_gtis(self):
        time = np.arange(1000) * 0.1 + 0.05
        lc_ref = Lightcurve(time, np.full(time.size, 10.0), dt=0.1, gti=[[0, 10]])
        lc_other = Lightcurve(time, np.full(time.size, 11.0), dt=0.1, gti=[[20, 30]])
        mb = MultibandLombScarglePowerspectrum([lc_ref, lc_other], norm="none")

        with pytest.raises(ValueError, match="no overlapping GTIs"):
            mb.lag_spectrum(reference_band=0)

    def test_lag_spectrum_rejects_too_few_common_gti_bins(self):
        time = np.arange(1000) * 0.1 + 0.05
        gti_ref = [[0, 10], [20, 30], [80, 100]]
        gti_other = [[9.9, 10], [29.9, 30], [40, 79.8]]
        lc_ref = Lightcurve(time, np.full(time.size, 10.0), dt=0.1, gti=gti_ref)
        lc_other = Lightcurve(time, np.full(time.size, 11.0), dt=0.1, gti=gti_other)
        mb = MultibandLombScarglePowerspectrum([lc_ref, lc_other], norm="none")

        with pytest.raises(ValueError, match="at least 3 bins in overlapping GTIs"):
            mb.lag_spectrum(reference_band=0)

    def test_invalid_inputs(self):
        different_time = np.arange(self.time.size) * 0.2
        different_dt = Lightcurve(different_time, self.lcs[1].counts, dt=0.2)
        with pytest.raises(ValueError, match="requires all bands to share the same bin time"):
            MultibandLombScarglePowerspectrum([self.lcs[0], different_dt], norm="frac")

        with pytest.raises(TypeError):
            MultibandLombScarglePowerspectrum(cast(Any, 1))

        events = EventList(time=np.arange(10.0))
        with pytest.raises(ValueError, match="Energy specification"):
            MultibandLombScarglePowerspectrum(events, dt=1)
        with pytest.raises(ValueError, match="bin time dt is required"):
            MultibandLombScarglePowerspectrum(events, energy_spec=(0.5, 4.5, 4, "lin"))
        with pytest.raises(ValueError, match="no energy values"):
            MultibandLombScarglePowerspectrum(events, dt=1, energy_spec=(0.5, 4.5, 4, "lin"))
        with pytest.raises(ValueError, match="no PI channels"):
            MultibandLombScarglePowerspectrum(
                events, dt=1, energy_spec=(0.5, 4.5, 4, "lin"), use_pi=True
            )

        empty_events = EventList(time=np.array([]), energy=np.array([]))
        with pytest.raises(ValueError, match="event list contains no events"):
            MultibandLombScarglePowerspectrum(empty_events, dt=1, energy_spec=(0.5, 4.5, 4, "lin"))

        one_band_events = EventList(
            time=np.array([0.5, 1.5]), energy=np.array([1.0, 1.0]), gti=[[0, 2]]
        )
        with pytest.raises(ValueError, match="Energy band .* contains no events"):
            MultibandLombScarglePowerspectrum(
                one_band_events, dt=0.1, energy_spec=(0.5, 2.5, 2, "lin")
            )

        mb = MultibandLombScarglePowerspectrum(self.lcs, norm="leahy")
        for invalid_reference in [True, 0.5, -1]:
            with pytest.raises(ValueError, match="reference_band must be an index"):
                mb.lag_spectrum(reference_band=cast(Any, invalid_reference))

    def test_compute_rms_runs(self):
        mb = MultibandLombScarglePowerspectrum(self.lcs, norm="frac")
        with pytest.warns(UserWarning, match="All power spectral bins have M<30"):
            rms, rms_err = mb.compute_rms(0.1, 1.0)

        assert np.isfinite(rms)
        assert np.isfinite(rms_err)
        assert rms > 0


class TestMultibandLombScargleCrossspectrum:
    @classmethod
    def setup_class(cls):
        cls.dt = 0.1
        cls.time = np.arange(1000) * cls.dt
        cls.freq_true = 0.237
        cls.lcs = [
            Lightcurve(
                cls.time,
                rng.poisson(20 + amplitude * np.sin(2 * np.pi * cls.freq_true * cls.time + phase)),
                dt=cls.dt,
            )
            for amplitude, phase in [(3, 0), (6, 0.4), (2, 0.8)]
        ]

    @pytest.mark.parametrize(
        "method",
        ["fast", pytest.param("slow", marks=pytest.mark.slow)],
    )
    def test_single_band_equals_lombscargle(self, method):
        mbc = MultibandLombScargleCrossspectrum([self.lcs[0]], norm="none", method=method)
        cs = LombScargleCrossspectrum(self.lcs[0], self.lcs[0], norm="none", method=method)

        assert np.array_equal(_required(mbc.freq), _required(cs.freq))
        assert np.array_equal(_required(mbc.unnorm_power)[0, 0], _required(cs.unnorm_power))
        assert np.array_equal(_required(mbc.power)[0, 0], _required(cs.power))

    def test_single_band_leahy_matches_lombscargle(self):
        mbc = MultibandLombScargleCrossspectrum([self.lcs[0]], norm="leahy")
        cs = LombScargleCrossspectrum(self.lcs[0], self.lcs[0], norm="leahy")

        assert np.allclose(_required(mbc.power)[0, 0], _required(cs.power))

    def test_diagonal_equals_single_band_powers(self):
        mbc = MultibandLombScargleCrossspectrum(self.lcs, norm="none")
        matrix = _required(mbc.unnorm_power)
        for i, lc in enumerate(self.lcs):
            ls = LombScarglePowerspectrum(lc, norm="none")

            assert np.array_equal(_required(ls.freq), _required(mbc.freq))
            assert np.array_equal(matrix[i, i], _required(ls.unnorm_power))

    def test_matrix_is_hermitian(self):
        mbc = MultibandLombScargleCrossspectrum(self.lcs, norm="none")
        matrix = _required(mbc.unnorm_power)
        transposed = np.conj(np.transpose(matrix, (1, 0, 2)))
        diagonal = np.array([matrix[i, i] for i in range(_required(mbc.n_bands))])

        assert np.allclose(matrix, transposed)
        assert np.allclose(diagonal.imag, 0)
        assert np.all(diagonal.real >= 0)

    def test_lag_matches_single_band_cross(self):
        time = np.arange(2000) * 0.05
        freq_true = 0.5
        delay = 0.1
        lc_ref = Lightcurve(time, 20 + 5 * np.sin(2 * np.pi * freq_true * time), dt=0.05)
        lc_delayed = Lightcurve(
            time,
            20 + 5 * np.sin(2 * np.pi * freq_true * (time - delay)),
            dt=0.05,
        )
        mbc = MultibandLombScargleCrossspectrum([lc_ref, lc_delayed], norm="none")
        freq, lag, lag_err = mbc.lag_spectrum(reference_band=0)
        cs = LombScargleCrossspectrum(lc_delayed, lc_ref, norm="none")
        peak = np.argmin(np.abs(freq - freq_true))

        assert np.array_equal(freq, _required(cs.freq))
        assert np.allclose(lag[1], cs.time_lag())
        assert np.isclose(lag[1, peak], delay, atol=0.01)
        assert np.allclose(lag[0], 0)
        assert lag_err is None

    def test_async_gti_pairs_are_nan_not_errors(self):
        time = np.arange(1000) * 0.1 + 0.05
        counts = np.full(time.size, 10.0)
        lc_ref = Lightcurve(time, counts, dt=0.1, gti=[[0, 10]])
        lc_other = Lightcurve(time, counts + 1, dt=0.1, gti=[[20, 30]])
        mbc = MultibandLombScargleCrossspectrum([lc_ref, lc_other], norm="none")
        matrix = _required(mbc.unnorm_power)

        assert np.all(np.isnan(matrix[0, 1]))
        assert np.all(np.isnan(matrix[1, 0]))
        assert np.all(np.isfinite(matrix[0, 0]))
        assert np.all(np.isfinite(matrix[1, 1]))
        with pytest.raises(ValueError, match="no overlapping GTIs"):
            mbc.lag_spectrum(reference_band=0)

    def test_async_gti_too_few_bins_raises_on_lag(self):
        time = np.arange(1000) * 0.1 + 0.05
        counts = np.full(time.size, 10.0)
        lc_ref = Lightcurve(time, counts, dt=0.1, gti=[[0, 10], [20, 30], [80, 100]])
        lc_other = Lightcurve(
            time, counts + 1, dt=0.1, gti=[[9.9, 10], [29.9, 30], [40, 79.8]]
        )
        mbc = MultibandLombScargleCrossspectrum([lc_ref, lc_other], norm="none")

        with pytest.raises(ValueError, match="at least 3 bins in overlapping GTIs"):
            mbc.lag_spectrum(reference_band=0)

    def test_single_band_with_gtis_matches_lombscargle(self):
        time = np.arange(1000) * self.dt
        gtis = np.array([[10.0, 30.0], [50.0, 90.0]])
        good = ((time >= gtis[0, 0]) & (time < gtis[0, 1])) | (
            (time >= gtis[1, 0]) & (time < gtis[1, 1])
        )
        counts = np.where(good, rng.poisson(20 + 4 * np.sin(2 * np.pi * 0.237 * time)), 1000)
        errors = np.where(good, 1.0, 100.0)
        lc = Lightcurve(time, counts, err=errors, err_dist="gauss", dt=self.dt, gti=gtis)
        mbc = MultibandLombScargleCrossspectrum([lc], norm="none")
        cs = LombScargleCrossspectrum(lc, lc, norm="none")

        assert np.array_equal(_required(mbc.freq), _required(cs.freq))
        assert np.array_equal(_required(mbc.unnorm_power)[0, 0], _required(cs.unnorm_power))
        assert np.array_equal(_required(mbc.power)[0, 0], _required(cs.power))

    def test_different_binning_raises_for_frac_norm(self):
        different_time = np.arange(self.time.size) * 0.2
        different_dt = Lightcurve(different_time, self.lcs[1].counts, dt=0.2)
        with pytest.raises(ValueError, match="requires all bands to share the same bin time"):
            MultibandLombScargleCrossspectrum([self.lcs[0], different_dt], norm="frac")

    def test_invalid_inputs(self):
        with pytest.raises(TypeError):
            MultibandLombScargleCrossspectrum(cast(Any, 1))
        with pytest.raises(ValueError, match="method must be one of"):
            MultibandLombScargleCrossspectrum(self.lcs, method="bogus")
        with pytest.raises(ValueError, match="norm must be one of"):
            MultibandLombScargleCrossspectrum(self.lcs, norm="bogus")

        events = EventList(time=np.arange(10.0))
        with pytest.raises(ValueError, match="Energy specification"):
            MultibandLombScargleCrossspectrum(events, dt=1)

        mbc = MultibandLombScargleCrossspectrum(self.lcs, norm="none")
        for invalid_reference in [True, 0.5, -1]:
            with pytest.raises(ValueError, match="reference_band must be an index"):
                mbc.lag_spectrum(reference_band=cast(Any, invalid_reference))

    def test_disabled_single_band_methods(self):
        mbc = MultibandLombScargleCrossspectrum(self.lcs, norm="none")
        method_names = [
            "phase_lag",
            "time_lag",
            "coherence",
            "rebin",
            "rebin_log",
            "compute_rms",
        ]
        for method_name in method_names:
            with pytest.raises(AttributeError, match="Not applicable"):
                getattr(mbc, method_name)()

    def test_band_arrays_are_not_array_attributes(self):
        mbc = MultibandLombScargleCrossspectrum(self.lcs, norm="none")
        mbp = MultibandLombScarglePowerspectrum(self.lcs, norm="none")

        for attr in [
            "energy",
            "energy_intervals",
            "energy_edges",
            "cross_matrix",
            "band_powers",
            "band_weights",
            "power_sumsq",
        ]:
            assert attr not in mbc.array_attrs()
            assert attr not in mbp.array_attrs()

        # Per-frequency arrays still are array attributes.
        assert "power" in mbp.array_attrs()
        assert "unnorm_power" in mbp.array_attrs()

    def test_empty_object(self):
        mbc = MultibandLombScargleCrossspectrum()
        assert mbc.freq is None
        assert mbc.n_bands is None
        with pytest.raises(ValueError, match="empty multiband periodogram"):
            mbc.lag_spectrum()


class TestMultibandFromStingrayTimeseries:
    @classmethod
    def setup_class(cls):
        cls.dt = 0.1
        cls.time = np.arange(1000) * cls.dt
        cls.freq_true = 0.237
        cls.counts = {
            label: rng.poisson(20 + amplitude * np.sin(2 * np.pi * cls.freq_true * cls.time))
            for label, amplitude in [("band0", 3), ("band1", 6), ("band2", 2)]
        }
        cls.errors = {label: np.full(cls.time.size, 1.0) for label in cls.counts}

    def _ts(self, with_errors=False):
        attrs = dict(self.counts)
        if with_errors:
            attrs.update({f"{label}_err": self.errors[label] for label in self.counts})
        ts = StingrayTimeseries(self.time, array_attrs=attrs, dt=self.dt)
        ts.labels = ["band0", "band1", "band2"]
        return ts

    def test_loader_matches_lightcurve_input(self):
        flux_attrs = ["band0", "band1", "band2"]
        mbc = MultibandLombScargleCrossspectrum.from_stingray_timeseries(
            self._ts(), flux_attrs=flux_attrs
        )
        lcs = [Lightcurve(self.time, self.counts[label], dt=self.dt) for label in flux_attrs]
        expected = MultibandLombScargleCrossspectrum(lcs)

        assert mbc.band_labels == flux_attrs
        assert np.array_equal(_required(mbc.freq), _required(expected.freq))
        assert np.array_equal(_required(mbc.unnorm_power), _required(expected.unnorm_power))
        assert np.array_equal(_required(mbc.power), _required(expected.power))

    def test_loader_on_powerspectrum_returns_powerspectrum(self):
        mbp = MultibandLombScarglePowerspectrum.from_stingray_timeseries(
            self._ts(), flux_attrs=["band0", "band1", "band2"], norm="leahy"
        )
        lcs = [Lightcurve(self.time, self.counts[label], dt=self.dt) for label in self.counts]
        expected = MultibandLombScarglePowerspectrum(lcs, norm="leahy")

        assert isinstance(mbp, MultibandLombScarglePowerspectrum)
        assert mbp.type == "powerspectrum"
        assert np.array_equal(_required(mbp.power), _required(expected.power))

    def test_loader_with_single_attribute_and_labels(self):
        mbc = MultibandLombScargleCrossspectrum.from_stingray_timeseries(
            self._ts(), flux_attrs="band0", band_labels=["single"]
        )

        assert mbc.n_bands == 1
        assert mbc.band_labels == ["single"]
        expected = MultibandLombScargleCrossspectrum(
            [Lightcurve(self.time, self.counts["band0"], dt=self.dt)], band_labels=["single"]
        )
        assert np.array_equal(_required(mbc.power), _required(expected.power))

    def test_loader_with_error_columns(self):
        ts = self._ts(with_errors=True)
        mbc = MultibandLombScargleCrossspectrum.from_stingray_timeseries(
            ts, flux_attrs=["band0", "band1"], error_flux_attrs=["band0_err", "band1_err"]
        )
        lcs = [
            Lightcurve(
                self.time,
                self.counts[label],
                err=self.errors[label],
                err_dist="gauss",
                dt=self.dt,
            )
            for label in ["band0", "band1"]
        ]
        expected = MultibandLombScargleCrossspectrum(lcs)

        assert mbc.err_dist == "gauss"
        assert np.array_equal(_required(mbc.power), _required(expected.power))

    def test_loader_invalid_inputs(self):
        with pytest.raises(TypeError, match="must be a StingrayTimeseries"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(
                cast(Any, [1, 2, 3]), flux_attrs="band0"
            )

        ts = self._ts()
        with pytest.raises(ValueError, match="no 'nope' attribute"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(ts, flux_attrs="nope")
        with pytest.raises(ValueError, match="at least one band"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(ts, flux_attrs=[])
        with pytest.raises(ValueError, match="same length as flux_attrs"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(
                ts, flux_attrs=["band0", "band1"], error_flux_attrs=["band0_err"]
            )
        with pytest.raises(ValueError, match="same length as flux_attrs"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(
                ts, flux_attrs=["band0", "band1"], band_labels=["only_one"]
            )
        with pytest.raises(ValueError, match="no 'missing_err' attribute"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(
                ts, flux_attrs=["band0"], error_flux_attrs=["missing_err"]
            )

    def test_loader_requires_dt_or_max_freq(self):
        ts = self._ts()
        ts.dt = 0
        with pytest.raises(ValueError, match="has no dt"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(ts, flux_attrs="band0")

        mbc = MultibandLombScargleCrossspectrum.from_stingray_timeseries(
            ts, flux_attrs="band0", max_freq=1.0
        )
        assert _required(mbc.n_bands) == 1

    def test_loader_rejects_single_band_only_arguments(self):
        ts = self._ts()
        with pytest.raises(TypeError, match="only applies to the single-band loaders"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(
                ts, ts, flux_attrs="band0"
            )
        with pytest.raises(TypeError, match="flux_attr"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(
                ts, flux_attr="band0"
            )
        with pytest.raises(TypeError, match="segment_size"):
            MultibandLombScargleCrossspectrum.from_stingray_timeseries(
                ts, flux_attrs="band0", segment_size=10
            )
        with pytest.raises(TypeError, match="power_type"):
            MultibandLombScarglePowerspectrum.from_stingray_timeseries(
                ts, flux_attrs="band0", power_type="real"
            )

    def test_loader_honors_gti(self):
        ts = self._ts()
        gti = [[10.0, 30.0]]
        mbc = MultibandLombScargleCrossspectrum.from_stingray_timeseries(
            ts, flux_attrs=["band0", "band1"], gti=gti
        )
        lcs = [
            Lightcurve(self.time, self.counts[label], dt=self.dt, gti=gti)
            for label in ["band0", "band1"]
        ]
        expected = MultibandLombScargleCrossspectrum(lcs)

        assert np.allclose(_required(mbc.freq), _required(expected.freq))
        assert np.allclose(_required(mbc.power), _required(expected.power))

from pathlib import Path
from typing import Union, overload, Tuple

import numpy as np
import torch
from sympy import lambdify, symbols
from torch import Tensor

from phringe.analysis.analysis import Analysis
from phringe.core.configuration import Configuration
from phringe.core.instrument import Instrument
from phringe.core.observation import Observation
from phringe.core.scene import Scene
from phringe.core.sources.planet import Planet
from phringe.io.nifits_writer import NIFITSWriter
from phringe.util.grid import get_meshgrid
from phringe.util.memory import get_device, iter_time_slices
from phringe.util.spectrum import get_blackbody_spectrum_si_units

import sys

class PHRINGE:
    """
    Main PHRINGE class.

    Parameters
    ----------
    seed : int or None
        Seed for the generation of random numbers. If None, a random seed is chosen.
    gpu_index : int or None
        Index corresponding to the GPU that should be used. If None or if the index is not available, the CPU is used.
    device : torch.device or None
        Device to use; alternatively to the index of the GPU. If None, the device is chosen based on the GPU index.
    grid_size : int
        Grid size used for the calculations.
    time_step_size : float
        Time step size used for the calculations. By default, this is the detector integration time. If it is smaller,
        the generated data will be rebinned to the detector integration times at the end of the calculations.
    extra_memory : int
        Extra memory factor to use for the calculations. This might be required to handle large data sets.

    Attributes
    ----------
    _detector_time_steps : torch.Tensor
        Detector time steps.
    _device : torch.device
        Device.
    _extra_memory : int
        Extra memory.
    _grid_size : int
        Grid size.
    _instrument : Instrument
        Instrument.
    _observation : Observation
        Observation.
    _scene : Scene
        Scene.
    _simulation_time_steps : torch.Tensor
        Simulation time steps.
    _time_step_size : float
        Time step size.
    analysis : Analysis
        Analysis object adding additional functionality.
    seed : int
        Seed.
    """

    def __init__(
            self,
            seed: int = None,
            gpu_index: int = None,
            device: torch.device = None,
            grid_size=40,
            time_step_size: float = None,
            extra_memory: int = 1
    ):
        self._detector_time_steps = None
        self._device = get_device(gpu_index) if device is None else device
        self._extra_memory = extra_memory
        self._grid_size = grid_size
        self._instrument = None
        self._observation = None
        self._scene = None
        self._simulation_time_steps = None
        self._time_step_size = time_step_size
        self.analysis = Analysis(self)

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

    @property
    def detector_time_steps(self):
        return torch.linspace(
            0,
            self._observation.total_integration_time,
            int(self._observation.total_integration_time / self._observation.detector_integration_time),
            device=self._device
        ) if self._observation is not None else None

    @property
    def _simulation_time_step_size(self):
        if self._time_step_size is not None and self._time_step_size < self._observation.detector_integration_time:
            return self._time_step_size
        else:
            return self._observation.detector_integration_time

    @property
    def simulation_time_steps(self):
        return torch.linspace(
            0,
            self._observation.total_integration_time,
            int(self._observation.total_integration_time / self._simulation_time_step_size),
            device=self._device
        ) if self._observation is not None else None

    @torch.inference_mode()
    def _get_unbinned_counts(self) -> Tensor:
        """Return the unbinned photoelectron counts of shape n_outputs x n_wavelengths x n_simulation_time_steps.

        Flow:
        1) photon rates [ph/s] of all sky sources + thermal photon rates [ph/s]
        2) conversion to electron rate [e-/s] with quantum efficiency
        3) addidition of dark current [e-/s] (flat over wavelength channels)
        4) integration over the simulation time step [e-], scaled by the ramp efficiency eta -> one Poisson draw (with
           the shot-noise variance factor kappa of the ramp fit, see _get_ramp_parameters)

        Returns
        -------
            A tensor of shape n_outputs x n_wavelengths x n_simulation_time_steps containing the counts.
        """
        n_time_steps = len(self.simulation_time_steps)
        n_wavelengths = len(self._instrument.wavelength_bin_centers)
        n_out = self._instrument.number_of_outputs
        n_grid = self._grid_size

        # Photon rate [ph/s] of all sky sources, accumulated over sources and time slices
        photon_rate = torch.zeros((n_out, n_wavelengths, n_time_steps), device=self._device)
        modulation_period = torch.tensor(self._observation.modulation_period, device=self._device, dtype=torch.float32)
        nulling_baseline = torch.tensor(self.get_nulling_baseline(), device=self._device, dtype=torch.float32)

        for source in self._scene._get_all_sources():
            for it_low, it_high in iter_time_slices(
                    n_time_steps,
                    n_wavelengths,
                    n_out,
                    n_grid,
                    self._device,
                    self._extra_memory
            ):
                sky_coordinates_x, sky_coordinates_y = source.sky_coordinates

                if sky_coordinates_x.shape[1] != 1:
                    sky_coordinates_x = sky_coordinates_x[:, it_low:it_high, :, :]
                    sky_coordinates_y = sky_coordinates_y[:, it_low:it_high, :, :]

                sky_brightness_distribution = source.sky_brightness_distribution

                if sky_brightness_distribution.shape[1] != 1:
                    sky_brightness_distribution = sky_brightness_distribution[None, :, it_low:it_high, :, :]
                else:
                    sky_brightness_distribution = sky_brightness_distribution[None, :, :, :, :]

                normalization = source.n_grid_points
                amplitude_perturbation, phase_perturbation, polarization_perturbation = self._prepare_perturbations(
                    it_low,
                    it_high
                )

                # Calculate the photon rate [ph/s] of shape (N_out x N_wavelengths x N_time_steps) for all time step slices
                # Within torch.sum, the shape is (N_out x N_wavelengths x N_time_steps x N_pix x N_pix)
                current_rate = (
                    torch.sum(
                        self._instrument.get_response(
                            kernels=False,
                            times=self.simulation_time_steps[None, it_low:it_high, None, None],
                            wavelength_bin_centers=self._instrument.wavelength_bin_centers[:, None, None, None],
                            x_sky_coordinates=sky_coordinates_x,
                            y_sky_coordinates=sky_coordinates_y,
                            modulation_period=modulation_period,
                            nulling_baseline=nulling_baseline,
                            amplitude_perturbation=amplitude_perturbation,
                            phase_perturbation=phase_perturbation,
                            polarization_perturbation=polarization_perturbation
                        )
                        * sky_brightness_distribution
                        / normalization
                        * self._instrument.wavelength_bin_widths[None, :, None, None, None], dim=(3, 4)
                    )
                )
                photon_rate[:, :, it_low:it_high] += current_rate

        # Add the thermal photon rate [ph/s] from independent, incoherent apertures 
        photon_rate = photon_rate + sum(self._get_thermal_rates().values())[None, :, None]

        # Photon -> electron conversion (QE + dark current) for all signals at once [e-/s]
        electron_rate = self._to_electron_rate(photon_rate)

        # Integrate over the simulation time step [e-]. Only the fraction eta = t_ramp / t_DIT of every DIT is used to
        # measure the signal (see _get_ramp_parameters), so the mean counts are eta * rate * dt.
        ramp = self._get_ramp_parameters()
        mean_counts = electron_rate * self._simulation_time_step_size * ramp['eta']

        # Photon (Poisson) noise, once. The ramp fit estimates the shot noise with variance kappa * mean instead of mean
        # draw from a Poisson with mean / kappa and scale by kappa (mean unchanged, variance kappa * mean).
        kappa = ramp['kappa']
        scaled_mean = mean_counts / kappa
        if self._device != torch.device('mps'):
            counts = torch.poisson(scaled_mean)
        else:
            counts = torch.poisson(scaled_mean.cpu()).to(self._device)

        return counts * kappa

    def _get_thermal_rates(self) -> dict:
        """Return the thermal photon rates [ph/s] per wavelength bin, split into their individual contributions:
        mirror, pre-fiber instrument environment and detector thermal emission.

        Unlike star/planet/local zodi/exozodi, none of this is sky light and it should not be
        filtered by the instrument's spatially-varying response, so it's computed once here rather
        than as a BaseSource run through get_response(). It is currently modeled constant in time. A contribution 
        is all zeros if its parameters (mirror_temperature, instrument_temperature, detector_temperature) are 
        not set on the instrument (the default)

        Returns
        -------
        dict[str, torch.Tensor]
            Keys 'mirror', 'instrument', 'detector'; each a tensor of shape n_wavelengths [ph/s].
        """
        instrument = self._instrument
        wavelengths = instrument.wavelength_bin_centers
        wavelength_widths = instrument.wavelength_bin_widths

        # Single-mode étendue (A * Omega = lambda^2), same for the mirror andn pre-fiber environment terms.
        etendue = wavelengths ** 2

        # Thermal photon rate [ph/s] per wavelength bin for each contribution
        mirror_rate = torch.zeros_like(wavelengths)
        instrument_rate = torch.zeros_like(wavelengths)
        detector_rate = torch.zeros_like(wavelengths)

        # Thermal noise of the mirror
        if instrument.mirror_temperature is not None:
            if instrument.mirror_emissivity is None or instrument.mirror_throughput is None:
                raise ValueError(
                    "mirror_temperature is set, but mirror_emissivity and/or mirror_throughput "
                    "are missing -- both are required to compute the mirror thermal contribution."
                )
            sub_throughput = instrument.throughput / instrument.mirror_throughput
            mirror_flux = (
                    instrument.mirror_emissivity
                    * sub_throughput
                    * get_blackbody_spectrum_si_units(instrument.mirror_temperature, wavelengths) # Nph / (m^2 s sr m)
                    * wavelength_widths
                    * etendue
            )
            mirror_rate = mirror_rate + mirror_flux

        # Thermal noise of the instrument (pre-fiber environment)
        if instrument.instrument_temperature is not None:
            if instrument.mirror_throughput is None or instrument.instrument_emissivity is None:
                raise ValueError(
                    "instrument_temperature is set, but mirror_throughput and/or "
                    "instrument_emissivity are missing -- both are required to compute the "
                    "pre-fiber environment's contribution."
                )
            sub_throughput = (1 + instrument.throughput / instrument.mirror_throughput) / 2
            instrument_flux = (
                    instrument.instrument_emissivity
                    * sub_throughput
                    * get_blackbody_spectrum_si_units(instrument.instrument_temperature, wavelengths) # Nph / (m^2 s sr m)
                    * wavelength_widths
                    * etendue
            )
            instrument_rate = instrument_rate + instrument_flux

        # Thermal noise of the detector
        if instrument.detector_temperature is not None:
            if (instrument.detector_wavelength_min is None or instrument.detector_wavelength_max is None
                    or instrument.pixel_size is None or instrument.pixels_per_wavelength_bin is None):
                raise ValueError(
                    "detector_temperature is set, but detector_wavelength_min/detector_wavelength_max/"
                    "pixel_size/pixels_per_wavelength_bin are missing -- all are required to compute "
                    "the detector thermal contribution."
                )
            # Detector background isn't separated into the wavelength channels since it is generated after the spectrography
            # Itegrate over the detector's full sensitivity range once and apply the same flat contribution to every wavelength bin.
            delta_wl = 1e-7
            detector_wavelengths = torch.arange(
                instrument.detector_wavelength_min,
                instrument.detector_wavelength_max,
                delta_wl,
                device=self._device
            )
            detector_area = instrument.pixel_size ** 2 * instrument.pixels_per_wavelength_bin
            detector_bb = get_blackbody_spectrum_si_units(instrument.detector_temperature, detector_wavelengths) # Nph / (m^2 s sr m)
            detector_flux = torch.pi * detector_area * torch.trapezoid(detector_bb, detector_wavelengths) # Nph / s
            detector_rate = detector_rate + detector_flux

        return {
            'mirror': mirror_rate,
            'instrument': instrument_rate,
            'detector': detector_rate,
        }

    def _get_dark_current_rate(self) -> Tensor:
        """Return the dark current electron rate [e-/s] per wavelength bin.

        Zeros if dark_current is not set on the instrument. The dark current is purely electronic, so it is not
        subject to quantum efficiency or throughput.

        Returns
        -------
        torch.Tensor
            The dark current rate of shape n_wavelengths [e-/s].
        """
        instrument = self._instrument
        wavelengths = instrument.wavelength_bin_centers
        dark_current_rate = torch.zeros_like(wavelengths)

        # Already in e-/s, generated internal to the pixel: must NOT be multiplied by quantum efficiency or throughput.
        # Same flat value applied to every wavelength bin (pixels_per_wavelength_bin), for the same reason
        # as the detector thermal term
        if instrument.dark_current is not None:
            if instrument.pixels_per_wavelength_bin is None:
                raise ValueError(
                    "dark_current is set, but pixels_per_wavelength_bin is missing -- it's "
                    "required to compute the number of pixels."
                )
            # Resolution correction: if the simulator uses a lower spectral resolving power than
            # the real instrument (spectral_resolving_power_instrument), each simulator bin spans
            # the wavelength range that several real (narrower) bins would have covered. Scaling by
            # n_bins_instrument / n_bins_simulator (preserves the true total dark current across the 
            # whole band). If spectral_resolving_power_instrument isn't set, no correction is 
            # applied (simulator resolving power is assumed to already be the real one).
            dark_current_flux = instrument.dark_current * self._get_pixels_per_wavelength_bin()
            dark_current_rate = dark_current_rate + dark_current_flux
        return dark_current_rate

    def _get_pixels_per_wavelength_bin(self) -> float:
        """Return the number of detector pixels per simulated wavelength bin (resolution corrected).

        If the simulator uses a lower spectral resolving power than the real instrument
        (spectral_resolving_power_instrument), each simulator bin spans the range of several real (narrower) bins, so
        the pixel count is scaled by n_bins_instrument / n_bins_simulator. Shared by dark current and read noise.
        """
        instrument = self._instrument
        if instrument.pixels_per_wavelength_bin is None:
            raise ValueError("pixels_per_wavelength_bin is required to compute the number of pixels.")
        resolution_correction = 1.0
        if instrument.spectral_resolving_power_instrument is not None:
            n_bins_instrument = instrument._count_wavelength_bins(instrument.spectral_resolving_power_instrument)
            n_bins_simulator = len(instrument.wavelength_bin_centers)
            resolution_correction = n_bins_instrument / n_bins_simulator
        return instrument.pixels_per_wavelength_bin * resolution_correction

    def _get_ramp_parameters(self) -> dict:
        """Return the readout (up-the-ramp) parameters of one detector integration (DIT).

        A DIT is a reset followed by n groups of m averaged frames. The signal is the least-squares slope of the ramp,
        which measures the electrons accumulated over t_ramp = (n - 1) * t_group = eta * t_DIT. Signal and shot noise
        are therefore computed over t_ramp, not over the whole DIT. The variance of the electrons accumulated over
        t_ramp is (Batalha et al. 2017, PASP 129, 064501, Eq. 1)

            var = 12 (n - 1) / (m n (n + 1)) * sigma_read^2                       (read noise)
                + 6 (n^2 + 1) / (5 n (n + 1)) * (n - 1) t_g * f                   (shot noise)
                - 2 (m^2 - 1) (n - 1) / (m n (n + 1)) * t_f * f                   (frame averaging),

        with f the total electron rate. The shot-noise terms describe the same photons as the Poisson draw, but the
        slope fit estimates them less efficiently: they equal kappa * f * t_ramp with

            kappa = 6 (n^2 + 1) / (5 n (n + 1)) - 2 (m^2 - 1) / (m^2 n (n + 1)).

        Modes (n = detector_groups, m = detector_frames_per_group, eta = detector_ramp_efficiency, all optional):
          - none given: eta = 1, kappa = 1, read variance 2 sigma_read^2 per pixel (correlated double sampling).
          - eta only (0 < eta <= 1): as above, signal and shot noise over eta * t_DIT.
          - n and m: eta = (n - 1) / (n + 1) (reset costs one group time), t_g = t_DIT / (n + 1), t_f = t_g / m.
          - n, m and eta: user eta <= (n - 1) / (n + 1) (extra overhead), t_g = eta * t_DIT / (n - 1), t_f = t_g / m.

        Returns
        -------
        dict
            eta, kappa, read_variance (e-^2 per output and wavelength bin, summed over the pixels of the bin, 0 if
            read_noise is not set), and, for up-the-ramp sampling, n, m, t_group, t_frame, t_ramp (otherwise None).
        """
        instrument = self._instrument
        n, m = instrument.detector_groups, instrument.detector_frames_per_group
        eta_user = instrument.detector_ramp_efficiency
        t_dit = float(self._observation.detector_integration_time)

        if (n is None) != (m is None):
            raise ValueError("detector_groups and detector_frames_per_group must be set together (or both left unset).")
        if eta_user is not None and not 0 < eta_user <= 1:
            raise ValueError(f"detector_ramp_efficiency must be in (0, 1], got {eta_user}.")

        read_noise_sq = float(instrument.read_noise) ** 2 if instrument.read_noise else 0.0
        n_pix = self._get_pixels_per_wavelength_bin() if read_noise_sq > 0 else 0.0

        if n is None:  # no up-the-ramp sampling: correlated double sampling
            return dict(eta=1.0 if eta_user is None else float(eta_user), kappa=1.0,
                        read_variance=2.0 * read_noise_sq * n_pix,
                        n=None, m=None, t_group=None, t_frame=None, t_ramp=None)

        if int(n) != n or int(m) != m or n < 2 or m < 1:
            raise ValueError(f"detector_groups must be an integer >= 2 and detector_frames_per_group an integer >= 1, "
                             f"got n={n}, m={m}.")
        n, m = int(n), int(m)
        eta_max = (n - 1) / (n + 1)  # reset costs one group time
        eta = eta_max if eta_user is None else float(eta_user)

        t_ramp = eta * t_dit
        t_g = t_ramp / (n - 1)
        t_f = t_g / m
        # Shot-noise terms of Eq. 1 (Batalha et al. 2017) divided by f * t_ramp: kappa * f * t_ramp = term 2 + term 3
        kappa = (6 * (n ** 2 + 1) / (5 * n * (n + 1)) * (n - 1) * t_g
                 - 2 * (m ** 2 - 1) * (n - 1) / (m * n * (n + 1)) * t_f) / t_ramp
        read_variance = n_pix * 12 * (n - 1) / (m * n * (n + 1)) * read_noise_sq
        return dict(eta=eta, kappa=kappa, read_variance=read_variance,
                    n=n, m=m, t_group=t_g, t_frame=t_f, t_ramp=t_ramp)

    def _to_electron_rate(self, photon_rate: Tensor, add_dark_current: bool = True) -> Tensor:
        """Convert a photon rate to the electron rate measured by the detector and add the detector noise source.

        Applies the quantum efficiency (photons -> electrons) and, optionally, adds the dark current.

        Parameters
        ----------
        photon_rate : torch.Tensor
            Photon rate [ph/s] of shape n_wavelengths or n_outputs x n_wavelengths x n_time_steps, e.g. one of the
            entries of _get_thermal_rates, their sum, or the total (astro + thermal) photon rate.
        add_dark_current : bool
            Whether to add the dark current [e-/s]. Set to False when converting a single contribution that should
            not carry the dark current.

        Returns
        -------
        torch.Tensor
            The electron rate [e-/s], same shape as photon_rate.
        """
        electron_rate = photon_rate * self._instrument.quantum_efficiency
        if add_dark_current:
            dark_current_rate = self._get_dark_current_rate()  # [e/s] per wavelength bin (n_wavelengths,)
            if photon_rate.ndim == 3:  # n_outputs x n_wavelengths x n_time_steps
                dark_current_rate = dark_current_rate[None, :, None]
            electron_rate = electron_rate + dark_current_rate
        return electron_rate

    def _prepare_perturbations(self, it_low: int, it_high: int) -> Tuple[
        Union[Tensor, None], Union[Tensor, None], Union[Tensor, None]]:
        """Get the perturbations for a given time step slice.

        Parameters
        ----------
        it_low : int
            Lower index of the time step slice.
        it_high : int
            Higher index of the time step slice.

        Returns
        -------
        Tuple[Union[Tensor, None], Union[Tensor, None], Union[Tensor, None]]
            Amplitude, phase, and polarization perturbations for the time step slice.
        """
        amplitude_perturbation = self._instrument.amplitude_perturbation.time_series[
            :, None, it_low:it_high, None, None] if self._instrument.amplitude_perturbation is not None else None
        phase_perturbation = self._instrument.phase_perturbation.time_series[
            :, :, it_low:it_high, None, None] if self._instrument.phase_perturbation is not None else None
        polarization_perturbation = self._instrument.polarization_perturbation.time_series[
            :, None, it_low:it_high, None, None] if self._instrument.polarization_perturbation is not None else None

        return amplitude_perturbation, phase_perturbation, polarization_perturbation

    def export_nifits(self, path: Path = Path('.'), filename: str = None, name_suffix: str = ''):
        NIFITSWriter().write(self, output_dir=path)

    def get_collector_positions(self):
        """Return the collector positions of the instrument as a tensor of shape (2 x N_inputs x N_time).

        Returns
        -------
        torch.Tensor
            Collector positions.
        """
        acm = self._instrument.array_configuration_matrix

        t, tm, b, q = symbols('t tm b q')
        acm_func = lambdify((t, tm, b, q), acm, modules='numpy')
        return acm_func(
            self.simulation_time_steps.cpu().numpy(),
            self._observation.modulation_period,
            self.get_nulling_baseline(),
            6
        )

    def get_counts(self, kernels: bool = False) -> Tensor:
        """Calculate and return the time-binned raw photoelectron counts for all outputs (N_outputs x N_wavelengths x N_time_steps)
        or for kernels (N_kernels x N_wavelengths x N_time_steps).

        Parameters
        ----------
        kernels : bool
            Whether to use kernels for the calculations. Default is True.

        Returns
        -------
        torch.Tensor
            Raw photoelectron counts.
        """
        counts_unbinned = self._get_unbinned_counts()
        binning_factor = int(round(len(self.simulation_time_steps) / len(self.detector_time_steps), 0))

        # Sum the simulation steps into detector integration times (DITs)
        b = binning_factor
        t = counts_unbinned.shape[2]
        t_trimmed = (t // b) * b
        counts = counts_unbinned[:, :, :t_trimmed].reshape(counts_unbinned.shape[0], counts_unbinned.shape[1], -1, b).sum(-1)

        # Read noise: Gaussian, independent per output, wavelength bin and DIT. It belongs to the detector frame, so it
        # is added once per DIT AFTER the binning (adding it per simulation step would inflate it by the binning factor)
        read_noise_var = self._get_ramp_parameters()['read_variance']
        if read_noise_var > 0:
            counts = counts + torch.randn_like(counts) * read_noise_var ** 0.5

        # The kernels are linear, so combining the binned outputs gives the same result as binning the kernels
        if kernels:
            kernels_torch = torch.tensor(self._instrument.kernels.tolist(), dtype=torch.float32, device=self._device)
            counts = torch.einsum('ij, jkl -> ikl', kernels_torch, counts)
        return counts

    def get_field_of_view(self) -> Tensor:
        """Return the field of view.

        Returns
        -------
        torch.Tensor
            Field of view.
        """
        return self._instrument._field_of_view

    def get_instrument_response(self, fov: float = 7.27e-7, kernels=False, perturbations=True) -> Tensor:
        """Get the empirical instrument response. This corresponds to an array of shape (n_out x n_wavelengths x
        n_time_steps x n_grid x n_grid) if kernels=False and (n_diff_out x n_wavelengths x n_time_steps x n_grid x
        n_grid) if kernels=True.

        Parameters
        ----------
        fov : float
            Field of view in rad for which to calculate the instrument response. Default is 7.27e-7 rad (150 mas).$

        kernels : bool
            Whether to use kernels for the calculations. Default is False.
        perturbations : bool
            Whether to include perturbations in the calculations. Default is True.

        Returns
        -------
        torch.Tensor
            Empirical instrument response.
        """
        modulation_period = torch.tensor(self._observation.modulation_period, device=self._device, dtype=torch.float32)

        nulling_baseline = torch.tensor(self.get_nulling_baseline(), device=self._device, dtype=torch.float32)

        times = self.simulation_time_steps[None, :, None, None]
        wavelengths = self._instrument.wavelength_bin_centers[:, None, None, None]
        x_coordinates, y_coordinates = get_meshgrid(
            fov,
            self._grid_size,
            self._device
        )
        x_coordinates = x_coordinates[None, None, :, :]
        y_coordinates = y_coordinates[None, None, :, :]

        if perturbations:
            amplitude_perturbation, phase_perturbation, polarization_perturbation = self._prepare_perturbations(
                0,
                times.shape[1]
            )
        else:
            amplitude_perturbation, phase_perturbation, polarization_perturbation = None, None, None

        response = self._instrument.get_response(
            kernels=kernels,
            times=times,
            wavelength_bin_centers=wavelengths,
            x_sky_coordinates=x_coordinates,
            y_sky_coordinates=y_coordinates,
            modulation_period=modulation_period,
            nulling_baseline=nulling_baseline,
            amplitude_perturbation=amplitude_perturbation,
            phase_perturbation=phase_perturbation,
            polarization_perturbation=polarization_perturbation
        )

        return response

    def get_fov_taper(
            self,
            fov: float = 7.27e-7,
    ) -> Tensor:
        """Return the FOV taper evaluated on the wavelength/spatial grid."""
        wavelengths = self._instrument.wavelength_bin_centers[:, None, None, None]
        x_coordinates, y_coordinates = get_meshgrid(
            fov,
            self._grid_size,
            self._device
        )
        x_coordinates = x_coordinates[None, None, :, :]
        y_coordinates = y_coordinates[None, None, :, :]

        return self._instrument._fov_taper_torch(
            wavelengths,
            x_coordinates,
            y_coordinates,
        )

    @overload
    def get_model_counts(
            self,
            spectral_energy_distribution: np.ndarray,
            x_position: float,
            y_position: float,
            kernels: bool = False,
    ) -> np.ndarray:
        ...

    @overload
    def get_model_counts(
            self,
            spectral_energy_distribution: np.ndarray,
            semi_major_axis: float,
            eccentricity: float,
            inclination: float,
            raan: float,
            argument_of_periapsis: float,
            true_anomaly: float,
            host_star_distance: float,
            host_star_mass: float,
            planet_mass: float,
            kernels: bool = False,
    ) -> np.ndarray:
        ...

    def get_model_counts(self, spectral_energy_distribution: np.ndarray, kernels: bool = False, **kwargs) -> np.ndarray:
        """Return the planet template (model) counts for a given spectral energy distribution and  either 1) sky
        coordinates or 2) orbital elements.The output array has shape (n_diff_out x n_wavelengths x n_time_steps) if
        kernels=True and (n_out x n_wavelengths x n_time_steps) if kernels=False.

        Parameters
        ----------
        spectral_energy_distribution : numpy.ndarray
            Spectral energy distribution in photons/(m^2 s m).
        kernels : bool
            Whether to use kernels for the calculations. Default is False.
        **kwargs
            Either x_position and y_position (both float, in radians) or semi_major_axis (float, in meters), eccentricity
            (float), inclination (float, in radians), raan (float, in radians), argument_of_periapsis (float, in radians),
            true_anomaly (float, in radians), host_star_distance (float, in meters), host_star_mass (float, in kg) and planet_mass
            (float, in kg).

        Returns
        -------
        numpy.ndarray
            Model counts.
        """
        times = self.get_time_steps().cpu().numpy()
        wavelength_bin_centers = self.get_wavelength_bin_centers()[:, None, None, None].cpu().numpy()
        wavelength_bin_widths = self.get_wavelength_bin_widths()[None, :, None, None, None].cpu().numpy()

        if np.array(spectral_energy_distribution).ndim == 0:
            spectral_energy_distribution = np.array(spectral_energy_distribution)[None, None, None, None, None]
        else:
            spectral_energy_distribution = spectral_energy_distribution[None, :, None, None, None]

        # Check which overload is used
        if 'x_position' in kwargs and 'y_position' in kwargs:
            x_position = kwargs['x_position']
            y_position = kwargs['y_position']
            x_positions = np.array([x_position])[None, None, None, None] if x_position is not None else None
            y_positions = np.array([y_position])[None, None, None, None] if y_position is not None else None
            times = times[None, :, None, None]

        else:
            semi_major_axis = kwargs['semi_major_axis']
            eccentricity = kwargs['eccentricity']
            inclination = kwargs['inclination']
            raan = kwargs['raan']
            argument_of_periapsis = kwargs['argument_of_periapsis']
            true_anomaly = kwargs['true_anomaly']
            host_star_distance = kwargs['host_star_distance']
            host_star_mass = kwargs['host_star_mass']
            planet_mass = kwargs['planet_mass']

            x, y = Planet._propagate_kepler_orbit(
                torch.tensor(times, device=self._device),
                semi_major_axis,
                eccentricity,
                inclination,
                raan,
                argument_of_periapsis,
                true_anomaly,
                planet_mass,
                host_star_mass,
                self._device
            )

            x_positions = x.cpu().numpy() / host_star_distance
            y_positions = y.cpu().numpy() / host_star_distance
            times = times[None, None, :, None, None]

        # Check if position is outside of field of view. If so, set factor to 0 to cancel the response
        fovs = self.get_field_of_view().cpu().numpy()
        factors = np.ones_like(fovs)
        x_pos_max = abs(x_positions).max()
        y_pos_max = abs(y_positions).max()
        for i, fov in enumerate(fovs):
            if x_pos_max > fov / 2 or y_pos_max > fov / 2:
                factors[i] = 0

        # Return the corresponding counts depending on kernel usage
        if kernels:
            response_func = self._instrument._response_kernels_numpy
            n_elements = self._instrument.kernels.shape[0]
        else:
            response_func = self._instrument._response_numpy
            n_elements = self._instrument.number_of_outputs

        # photon rate
        response = np.concatenate([response_func[i](
            times,
            wavelength_bin_centers,
            x_positions,
            y_positions,
            self._observation.modulation_period,
            self.get_nulling_baseline(),
            *[0 for _ in range(self._instrument.number_of_inputs)],
            *[0 for _ in range(self._instrument.number_of_inputs)],
            *[0 for _ in range(self._instrument.number_of_inputs)]
        ) for i in range(n_elements)])

        # electron counts per wavelength bin (n_outputs x n_wavelengths x n_time_steps)
        # consistent with get_counts
        counts = (response
                  * spectral_energy_distribution
                  * self._observation.detector_integration_time
                  * wavelength_bin_widths
                  * self._instrument.quantum_efficiency
                  * self._get_ramp_parameters()['eta']  # signal is accumulated over t_ramp = eta * t_DIT
                  * factors[None, :, None, None, None]
                  )
        return counts[:, :, :, 0, 0]

    def get_null_depth(self) -> Tensor:
        """Return the null depth as an array of shape (n_diff_out x n_wavelengths x n_time_steps).


        Returns
        -------
        torch.Tensor
            Null depth.
        """
        if self._scene.star is None:
            raise ValueError('Null depth can only be calculated for a scene with a star.')

        star_sky_brightness = self._scene.star.sky_brightness_distribution
        star_sky_coordinates = self._scene.star.sky_coordinates

        x_max = star_sky_coordinates[0].max()
        diff_ir_emp = self.get_instrument_response(fov=2 * abs(x_max), kernels=True, perturbations=True)
        imax = torch.sum(star_sky_brightness, dim=(1, 2))
        imin = torch.sum(diff_ir_emp @ star_sky_brightness[None, :, None, :, :], dim=(3, 4))
        null = abs(imin / imax[None, :, None])
        return null

    def get_nulling_baseline(self) -> float:
        """Return the nulling baseline. If it has not been set manually, it is calculated using the observation and instrument parameters.


        Returns
        -------
        float
            Nulling baseline.

        Returns
        -------
        torch.Tensor
            Indices of the time slices.
        """
        return self._observation._nulling_baseline

    def get_source_spectrum(self, source_name: str) -> Tensor:
        """Return the spectral energy distribution of a source.

        Parameters
        ----------
        source_name : str
            Name of the source.

        Returns
        -------
        torch.Tensor
            Spectral energy distribution of the source.
        """
        return self._scene._get_source(source_name).spectral_energy_distribution

    def get_time_steps(self) -> Tensor:
        """Return the detector time steps.

        Returns
        -------
        torch.Tensor
            Detector time steps.
        """

        return self.detector_time_steps

    def get_wavelength_bin_centers(self) -> Tensor:
        """Return the wavelength bin centers.

        Returns
        -------
        torch.Tensor
            Wavelength bin centers.
        """
        return self._instrument.wavelength_bin_centers

    def get_wavelength_bin_edges(self) -> Tensor:
        """Return the wavelength bin edges.

        Returns
        -------
        torch.Tensor
            Wavelength bin edges.
        """
        return self._instrument.wavelength_bin_edges

    def get_wavelength_bin_widths(self) -> Tensor:
        """Return the wavelength bin widths.

        Returns
        -------
        torch.Tensor
            Wavelength bin widths.
        """
        return self._instrument.wavelength_bin_widths

    def set(self, entity: Union[Instrument, Observation, Scene, Configuration]):
        """Set the instrument, observation, scene, or configuration.

        Parameters
        ----------
        entity : Instrument or Observation or Scene or Configuration
            Instrument, observation, scene, or configuration.
        """
        entity._phringe = self
        if isinstance(entity, Instrument):
            self._instrument = entity
        elif isinstance(entity, Observation):
            self._observation = entity
        elif isinstance(entity, Scene):
            self._scene = entity
        elif isinstance(entity, Configuration):
            self._observation = Observation(**entity.config_dict['observation'], _phringe=self)
            self._instrument = Instrument(**entity.config_dict['instrument'], _phringe=self)
            self._scene = Scene(**entity.config_dict['scene'], _phringe=self)
        else:
            raise ValueError(f'Invalid entity type: {type(entity)}')

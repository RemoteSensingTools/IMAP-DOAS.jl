"""Compare radiance-space SIF grids on identical observations and plot the accuracy/cost tradeoff."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import tomllib
except ImportError:
    import tomli as tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # examples/imapdoas_product.py
from imapdoas_product import Product  # noqa: E402

# Observations and layout of a fit, which must not depend on the grid.
PIXEL_INPUTS = ('detector_nm', 'mask', 'detector_pixel', 'radiance', 'noise_sigma')


def settings(file):
    """The high-resolution spacing is the only allowed science setting change."""
    config = tomllib.loads(file.attrs['oco_settings_toml'])
    assert 'window_grid_step_nm' not in config
    step_pm = 1000 * config.pop('grid_step_nm')
    return step_pm, config


def same(x, y, label):
    x, y = np.asarray(x), np.asarray(y)
    if not np.array_equal(x, y, equal_nan=np.issubdtype(x.dtype, np.inexact)):
        raise ValueError(f'{label} differs between grids')


def inputs(fit):
    """A fit's observations and layout (`Fit`): detector pixels, per-window scales, fit space and states."""
    values = {key: fit.pixels(key) for key in PIXEL_INPUTS}
    return dict(values, radiance_scale_photons=fit['radiance_scale_photons'], fit_space=fit.static('fit_space'),
                names=fit.names)


def location(fit):
    return f'{fit.product.path.name} row {fit.row} {fit.group}'


def sample(fit, ref, window):
    """Report differences at the fitted state in the units of the reference product.

    Products store spectra and SIF in Float32, which bounds the smallest resolvable change."""
    mask = ref.pixels('mask').astype(bool)
    scale = ref.pixels('noise_sigma')[mask].astype(float)
    if not len(scale) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f'{location(ref)}: invalid fitted-channel noise')
    model = (fit.pixels('modeled')[mask].astype(float) - ref.pixels('modeled')[mask]) / scale
    amplitude, target_amplitude = (float(g.window('sif_amplitude', window)) for g in (fit, ref))
    sif_sigma, sigma = (float(g.window('sif_sigma', window)) for g in (fit, ref))
    names = list(ref.names)
    state = fit.state
    state_delta = state - ref.state
    shift_index = names.index('shift'+window[1:])
    ancillary_index = names.index({'w758':'h2o758','w770':'pressure770'}[window])
    if not np.isfinite(sigma) or sigma <= 0 or sif_sigma <= 0:
        raise ValueError(f'{location(ref)}: SIF comparison requires positive posterior uncertainties')
    metrics = dict(sif=amplitude, sif_sigma=sif_sigma,
                spectral_rms_noise=np.sqrt(np.mean(model**2)),
                sif_delta_sigma=(amplitude - target_amplitude) / sigma,
                shift_pm=state[shift_index], shift_delta_pm=state_delta[shift_index],
                ancillary=state[ancillary_index], ancillary_delta=state_delta[ancillary_index],
                chi2=float(fit['chi2']), chi2_delta=float(fit['chi2']) - float(ref['chi2']))
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError(f'{location(fit)}: nonfinite quantity in a converged common fit')
    return metrics


def compare(directory):
    timing = pd.read_csv(directory/'timings.csv')
    steps = sorted(timing.step_pm.unique())
    times = timing.groupby('step_pm').wall_s
    rows = []
    with ExitStack() as stack:
        files = [stack.enter_context(Product(directory/f'grid_{s}pm.nc')) for s in steps]
        ref = files[0]
        backend = ref.attrs['backend']
        ids = ref['sounding_id']
        assert len(np.unique(ids)) == len(ids)
        _,reference_settings = settings(ref)
        for step, f in zip(steps, files):
            recorded,config = settings(f)
            assert np.isclose(recorded,step,rtol=4*np.finfo(float).eps,atol=0) and config == reference_settings
            hashes = {k for k in f.attrs if k.endswith('sha256')} - {'sequence_checkpoint_sha256'}
            assert hashes == {k for k in ref.attrs if k.endswith('sha256')} - {'sequence_checkpoint_sha256'}
            assert all(f.attrs[k] == ref.attrs[k] for k in hashes | {'backend','precision','native_fixed_inputs_toml'})
            same(f['sounding_id'],ref['sounding_id'],f'{f.path.name} sounding_id')
        for i,sid in enumerate(ids):
            for window in ('w758','w770'):
                fits = [f.fit(i,window) for f in files]
                baseline = next((fit for fit in fits if fit is not None),None)
                statuses = ['missing' if g is None else g.status for g in fits]
                usable = [g is not None and bool(g.window('sif_usable',window)) for g in fits]
                common = all(status=='converged' for status in statuses) and all(usable)
                for j,(step,fit) in enumerate(zip(steps,fits)):
                    ready = fit is not None
                    if ready:
                        expected = inputs(baseline)
                        for key,value in inputs(fit).items():
                            same(value,expected[key],f'{location(fit)} {key}')
                    paired = ready and fits[0] is not None
                    row = dict(backend=backend,step_pm=step,window=window,sounding_id=int(sid),
                               footprint=int(ref['footprint'][i]),frame=int(ref['frame'][i]),
                               scene_status=files[j].label('status',i), ready=ready,
                               ready_changed=ready!=(fits[0] is not None),status=statuses[j],
                               converged=statuses[j]=='converged',usable=usable[j],
                               status_changed=statuses[j]!=statuses[0],usable_changed=usable[j]!=usable[0],
                               walking_changed=paired and fit['previous_frame_prior']!=fits[0]['previous_frame_prior'],
                               iterations=int(fit['iterations']) if ready else np.nan)
                    if common:
                        row.update(sample(fit,fits[0],window))
                    rows.append(row)
    pairs = pd.DataFrame(rows)
    metrics = ('sif_delta_sigma','spectral_rms_noise','chi2_delta','shift_delta_pm','ancillary_delta')
    for key in ('chi2',*metrics):
        if key not in pairs:
            pairs[key] = np.nan
    summary = []
    for (step,win),g in pairs.groupby(['step_pm','window']):
        result = dict(backend=backend,step_pm=step,reference_pm=steps[0],window=win,slots=len(ids),
                      wall_s=times.median()[step],min_s=times.min()[step],max_s=times.max()[step],
                      ready=g.ready.sum(),ready_changes=g.ready_changed.sum(),converged=g.converged.sum(),status_changes=g.status_changed.sum(),
                      usable_changes=g.usable_changed.sum(),walking_changes=g.walking_changed.sum(),
                      median_iterations=g.iterations.median(),common=g.chi2.count(),median_chi2=g.chi2.median())
        for metric in metrics:
            vals = g[metric].dropna()
            assert np.isfinite(vals).all()
            result['p95_abs_'+metric] = np.quantile(abs(vals),0.95) if len(vals) else np.nan
            result['max_abs_'+metric] = max(abs(vals)) if len(vals) else np.nan
        summary.append(result)
    return pd.DataFrame(summary),pairs


def plot(table, dest):
    fig,axes = plt.subplots(1,3,figsize=(11,3.5),constrained_layout=True)
    for backend,data in table.groupby('backend'):
        group = data[data.window=='w758'].sort_values('step_pm')
        axes[0].plot(group.step_pm,group.wall_s,'o-',label=backend)
        axes[0].fill_between(group.step_pm.to_numpy(),group.min_s.to_numpy(),group.max_s.to_numpy(),alpha=.14)
        for win,g in data.groupby('window'):
            g = g[g.step_pm>g.reference_pm]
            for ax,field in zip(axes[1:],['sif_delta_sigma','spectral_rms_noise']):
                gpu = backend=='NVIDIA'
                ax.plot(g.step_pm,g['p95_abs_'+field],marker='x' if gpu else 'o',fillstyle='none',
                        color={'w758':'tab:blue','w770':'tab:orange'}[win],
                        linestyle='--' if gpu else '-',label=f'{win[1:]} nm {backend}')
    for ax,title in zip(axes,['Retrieval wall time (s)','p95 SIF change (posterior σ)','p95 model RMS change (detector σ)']):
        ax.set(xscale='log',yscale='log',xlabel='Model grid spacing (pm)',title=title)
        ax.grid(alpha=.2,which='both')
    steps = sorted(table.step_pm.unique())
    for i,ax in enumerate(axes):
        ticks = steps if i==0 else steps[1:]
        ax.set_xticks(ticks, labels=[f'{s:g}' for s in ticks], fontsize=8)
        ax.tick_params(axis='x',which='minor',bottom=False,labelbottom=False)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=7)
    for ext in ('png','pdf'):
        fig.savefig(dest/f'grid_convergence.{ext}',dpi=180)
    plt.close(fig)


def plot_spectrum(directory, pairs, dest):
    """Select a 770 nm fit near the 95th percentile of the coarse-grid SIF change."""
    coarse, fine = pairs.step_pm.max(), pairs.step_pm.min()
    sample = pairs[(pairs.step_pm==coarse) & (pairs.window=='w770')].dropna(subset=['sif_delta_sigma'])
    if sample.empty:
        return
    change = sample.sif_delta_sigma.abs()
    sid = int(sample.loc[(change-change.quantile(.95)).abs().idxmin(),'sounding_id'])
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(8,6),constrained_layout=True,
                            gridspec_kw={'height_ratios':[2,1,1]})
    spectra = []
    for step in (coarse,fine):
        with Product(directory/f'grid_{step}pm.nc') as f:
            row, = np.flatnonzero(f['sounding_id']==sid)
            fit = f.fit(row,'w770')
            mask = fit.pixels('mask').astype(bool)
            wl,obs,noise,model = (fit.pixels(k)[mask] for k in ('detector_nm','radiance','noise_sigma','modeled'))
            if not spectra:
                axes[0].plot(wl,obs,'k.',label='L1B measurement')
                axes[1].axhspan(-1,1,color='.88',label='±1σ measurement noise')
            axes[0].plot(wl,model,label=f'{step:g} pm')
            axes[1].plot(wl,(obs-model)/noise)
            spectra.append(model)
    axes[2].plot(wl,(spectra[0]-spectra[1])/noise,color='tab:purple')
    axes[2].axhline(0,color='.6',lw=.7)
    axes[0].set(title=f'OCO-2 770 nm · sounding {sid}',ylabel='Normalized radiance')
    axes[1].set_ylabel('Observed − model (σ)')
    axes[2].set(ylabel='Coarse − fine (σ)',xlabel='Detector wavelength (nm)')
    axes[0].legend(ncol=3,fontsize=8)
    axes[1].legend(fontsize=8)
    for ext in ('png','pdf'):
        fig.savefig(dest/f'grid_spectrum.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('directories',type=Path,nargs='+')
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    summary,pairs=zip(*(compare(d) for d in args.directories))
    table=pd.concat(summary,ignore_index=True)
    table.to_csv(args.output/'summary.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(args.output/'sounding_pairs.csv',index=False)
    plot(table,args.output)
    plot_spectrum(args.directories[0],pairs[0],args.output)

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .core import (FACTORS, METRICS, RAW, calculate, ci_conventions,
                   describe, encode, interaction_type, p_add_one, support)
from .baselines import histogram_bins, information
from .spatial import distance_weights, spatial_permutations, spatial_values


def csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def progress(name, i, b):
    if (i+1) % max(1, b//10) == 0:
        print(f'[{name}] {i+1}/{b}', flush=True)


def design(frame):
    codes, levels = {}, {}
    for factor in FACTORS:
        codes[factor], levels[factor] = encode(frame[factor].to_numpy())
    pairs = list(combinations(FACTORS, 2))
    for first, second in pairs:
        # Integer product avoids collisions in concatenated text labels.
        product = codes[first]*len(levels[second])+codes[second]
        products, codes[(first, second)] = np.unique(product, return_inverse=True)
        levels[(first, second)] = np.array([
            str(levels[first][p//len(levels[second])])+' x '+str(levels[second][p%len(levels[second])])
            for p in products])
    return codes, levels, pairs


def descriptives(frame, directory):
    rows = [dict(factor='OVERALL', level='All', n_countries=frame.ADM0_A3.nunique(),
                 **describe(frame.POP_MAX))]
    for factor in FACTORS:
        for level, group in frame.groupby(factor, sort=True):
            rows.append(dict(factor=factor, level=level, n_countries=group.ADM0_A3.nunique(),
                             **describe(group.POP_MAX)))
    csv(rows, directory/'layer_descriptives.csv')


def main_fd(frame, directory, b, seed, alpha):
    y = frame.POP_MAX.to_numpy(float)
    code_map, levels, _ = design(frame)
    stats, final_stats, tests, final_tests, all_draws = [], [], [], [], {}
    for fi, factor in enumerate(FACTORS):
        codes = code_map[factor]
        raw, indices = calculate(y, codes)
        counts = np.bincount(codes)
        stats.append(dict(factor=factor, n=len(y), n_countries=frame.ADM0_A3.nunique(),
                          n_strata=len(counts), min_stratum_n=int(counts.min()), **raw))
        final_stats.append(dict(factor=factor, n=len(y), n_countries=frame.ADM0_A3.nunique(),
                                n_strata=len(counts), min_stratum_n=int(counts.min()), **indices))
        rng = np.random.default_rng(seed+fi*10007)
        draws = np.empty((b, len(RAW)))
        for i in range(b):
            perm_raw, _ = calculate(y, rng.permutation(codes))
            draws[i] = [perm_raw[m] for m in RAW]
            progress('main FD '+factor, i, b)
        all_draws[factor] = draws
        for mi, (metric, raw_name) in enumerate(zip(METRICS, RAW)):
            exceed, p = p_add_one(draws[:, mi], raw[raw_name])
            tests.append(dict(factor=factor, metric=metric, raw_statistic=raw_name,
                              observed_raw=raw[raw_name], B=b, exceed=exceed,
                              p_add_one=p, significant=p < alpha, seed=seed+fi*10007,
                              equivalence='raw_and_paper_index_same_FD_p_fixed_y'))
            final_tests.append(dict(factor=factor, metric=metric, observed_final=indices[metric],
                                    raw_statistic=raw_name, observed_raw=raw[raw_name], B=b, exceed=exceed,
                                    p_add_one=p, significant=p < alpha, seed=seed+fi*10007,
                                    final_scale='paper_defined_normalization_q_unchanged',
                                    equivalence='raw_and_paper_index_same_FD_p_fixed_y'))
    csv(stats, directory/'fd_raw_statistics.csv')
    csv(final_stats, directory/'fd_final_statistics.csv')
    csv(tests, directory/'fd_significance.csv')
    csv(final_tests, directory/'fd_final_significance.csv')
    np.savez_compressed(directory/'fd_null_raw.npz', raw_names=np.array(RAW), **all_draws)


def main_ed_id(frame, directory, b, seed, alpha):
    convention = 'paper_literal'
    probs = ci_conventions(alpha)[convention]
    y = frame.POP_MAX.to_numpy(float)
    code_map, _, pairs = design(frame)
    observed = {key: calculate(y, code) for key, code in code_map.items()}
    e = np.empty((b, len(pairs), len(METRICS)))
    contrasts = np.empty((b, len(pairs), len(METRICS), 3))
    rng = np.random.default_rng(seed+801)
    for i in range(b):
        index = rng.integers(0, len(y), size=len(y))
        sample_y = y[index]
        values = {key: calculate(sample_y, code[index])[1] for key, code in code_map.items()}
        for pi, (first, second) in enumerate(pairs):
            for mi, metric in enumerate(METRICS):
                s1, s2, sj = values[first][metric], values[second][metric], values[(first,second)][metric]
                e[i, pi, mi] = s1-s2
                contrasts[i, pi, mi] = [sj-min(s1,s2), sj-max(s1,s2), sj-s1-s2]
        progress('main paired ED/ID bootstrap', i, b)
    np.savez_compressed(directory/'ed_id_bootstrap_paper_indices.npz', ecology=e,
                        interaction_contrasts=contrasts, metrics=np.array(METRICS),
                        pairs=np.array(pairs), comparisons=np.array(['joint_minus_min','joint_minus_max','joint_minus_sum']))
    ecology, interaction = [], []
    for pi, (first, second) in enumerate(pairs):
        counts = np.bincount(code_map[(first,second)])
        for mi, (metric, raw_name) in enumerate(zip(METRICS, RAW)):
            s1, s2 = observed[first][1][metric], observed[second][1][metric]
            sj = observed[(first,second)][1][metric]
            lo, hi = np.quantile(e[:,pi,mi], probs, method='linear')
            ecology.append(dict(factor_1=first, factor_2=second, metric=metric,
                                raw_statistic=raw_name,
                                raw_difference=observed[first][0][raw_name]-observed[second][0][raw_name],
                                difference_paper_index=s1-s2,
                                bootstrap_median=float(np.median(e[:,pi,mi])), ci_low=lo, ci_high=hi,
                                significant=bool(lo>0 or hi<0), B=b, alpha=alpha,
                                quantile_low=probs[0], quantile_high=probs[1],
                                ci_level=probs[1]-probs[0], ci_convention=convention))
            ci = np.quantile(contrasts[:,pi,mi,:], probs, axis=0, method='linear')
            kind = interaction_type(s1,s2,sj)
            interaction.append(dict(factor_1=first, factor_2=second, metric=metric,
                                    raw_statistic=raw_name,
                                    single_1_raw=observed[first][0][raw_name],
                                    single_2_raw=observed[second][0][raw_name],
                                    joint_raw=observed[(first,second)][0][raw_name],
                                    interaction_type=kind,
                                    joint_minus_min_ci_low=ci[0,0], joint_minus_min_ci_high=ci[1,0],
                                    joint_minus_max_ci_low=ci[0,1], joint_minus_max_ci_high=ci[1,1],
                                    joint_minus_sum_ci_low=ci[0,2], joint_minus_sum_ci_high=ci[1,2],
                                    bootstrap_supported=support(kind, ci[:,0], ci[:,1], ci[:,2]),
                                    n_joint_levels=len(counts), min_joint_n=int(counts.min()),
                                    joint_levels_lt_30=int((counts<30).sum()),
                                    B=b, alpha=alpha, ci_level=probs[1]-probs[0], ci_convention=convention))
    csv(ecology, directory/f'ed_significance_{convention}.csv')
    csv(interaction, directory/f'id_significance_{convention}.csv')


def main_robustness(frame, directory, b_perm, b_boot, b_cluster, seed, alpha):
    """All previous robustness tasks; all draws retained, all five raw statistics."""
    y = frame.POP_MAX.to_numpy(float)
    codes, levels = encode(frame.CONTINENT)
    raw, _ = calculate(y,codes)
    country_codes, country_levels = encode(frame.ADM0_A3)
    country_indices = [np.flatnonzero(country_codes==i) for i in range(len(country_levels))]
    country_continent = np.array([codes[index[0]] for index in country_indices])
    for i, index in enumerate(country_indices):
        if np.unique(codes[index]).size != 1:
            raise ValueError('Country has multiple continent labels')
    rng = np.random.default_rng(seed+501)
    perm = np.empty((b_perm,len(RAW)))
    for i in range(b_perm):
        shuffled = rng.permutation(country_continent)[country_codes]
        result,_ = calculate(y,shuffled)
        perm[i] = [result[m] for m in RAW]
        progress('country cluster permutation',i,b_perm)
    rows=[]
    for j,m in enumerate(RAW):
        exceed,p=p_add_one(perm[:,j],raw[m])
        rows.append(dict(raw_statistic=m, observed_raw=raw[m], B=b_perm,
                         exceed=exceed,p_add_one=p,significant=p<alpha))
    csv(rows,directory/'country_cluster_fd_significance.csv')
    np.savez_compressed(directory/'country_cluster_fd_null_raw.npz',draws=perm,raw_names=np.array(RAW))
    city_groups = [np.flatnonzero(codes==i) for i in range(len(levels))]
    country_groups = [np.flatnonzero(country_continent==i) for i in range(len(levels))]
    bootstrap_rows=[]
    for name,b,offset in [('city_stratified',b_boot,601),('country_cluster_stratified',b_cluster,701)]:
        rng=np.random.default_rng(seed+offset)
        draws=np.empty((b,len(RAW)))
        for i in range(b):
            if name=='city_stratified':
                index=np.concatenate([rng.choice(g,len(g),replace=True) for g in city_groups])
            else:
                selected=np.concatenate([rng.choice(g,len(g),replace=True) for g in country_groups])
                index=np.concatenate([country_indices[c] for c in selected])
            result,_=calculate(y[index],codes[index])
            draws[i]=[result[m] for m in RAW]
            progress(name+' bootstrap',i,b)
        csv(pd.DataFrame(draws,columns=RAW),directory/f'{name}_bootstrap_raw.csv')
        for convention,probs in ci_conventions(alpha).items():
            for j,m in enumerate(RAW):
                lo,hi=np.quantile(draws[:,j],probs,method='linear')
                bootstrap_rows.append(dict(analysis=name,raw_statistic=m, observed_raw=raw[m],
                                           bootstrap_median=float(np.median(draws[:,j])),ci_low=lo,ci_high=hi,
                                           B=b,ci_convention=convention,ci_level=probs[1]-probs[0]))
    csv(bootstrap_rows,directory/'bootstrap_raw_intervals.csv')
    top_index=frame.nlargest(10,'POP_MAX').index.to_numpy()
    frame.loc[top_index].to_csv(directory/'largest_10_cities.csv',index=False,encoding='utf-8-sig')
    lo,hi=np.quantile(y,[.01,.99],method='linear')
    samples=[('complete_sample',y,codes),
             ('delete_largest_10',np.delete(y,top_index),np.delete(codes,top_index)),
             ('winsor_two_sided_1pct',np.clip(y,lo,hi),codes)]
    place=frame.FEATURECLA.to_numpy()=='Populated place'
    samples.append(('only_Populated_place',y[place],codes[place]))
    sensitivity=[]
    for name,sy,sc in samples:
        result,_=calculate(sy,sc)
        sensitivity.append(dict(analysis=name,n=len(sy),winsor_low=lo,winsor_high=hi,**result))
    csv(sensitivity,directory/'sensitivity_raw_statistics.csv')
    loo=[]
    for ci,country in enumerate(country_levels):
        keep=country_codes!=ci
        result,_=calculate(y[keep],codes[keep])
        index=country_indices[ci][0]
        loo.append(dict(ADM0_A3=country,country=frame.ADM0NAME.iloc[index],
                        continent=frame.CONTINENT.iloc[index],n_removed=len(country_indices[ci]),
                        absolute_C_CV_change=abs(result['C_CV']-raw['C_CV']),**result))
    csv(pd.DataFrame(loo).sort_values('absolute_C_CV_change',ascending=False),directory/'leave_one_country_out_raw.csv')


def baseline_experiment(frame, directory, b, seed, alpha, bins, jobs, resume,
                        qs_scheme='both', allow_slow=False):
    y=frame.POP_MAX.to_numpy(float)
    code_map,levels,pairs=design(frame)
    ybins,edges=histogram_bins(y,bins)
    csv([dict(bin=i,lower=edges[i],upper=edges[i+1],n=int((ybins==i).sum())) for i in range(bins)],
        directory/'population_histogram_bins.csv')
    labels=list(FACTORS)+pairs
    matrix=np.stack([code_map[key] for key in labels])
    weight_path=directory/'inverse_distance_weights.npy'
    weights,spatial_meta=distance_weights(frame.LATITUDE.to_numpy(float),frame.LONGITUDE.to_numpy(float),weight_path)
    qvalues,gamma,gammas=spatial_values(y,matrix,weights)
    singles,rawstats,details,observed={},[],[],{}
    for ki,key in enumerate(labels):
        native,info_raw,layers=information(code_map[key],ybins,bins)
        q=calculate(y,code_map[key])[1]['q']
        values=dict(q=q,qs=qvalues[ki],**native)
        observed[key]=values
        names=dict(factor=key) if isinstance(key,str) else dict(factor_1=key[0],factor_2=key[1])
        record=dict(**names,**values,**info_raw,gamma_global=gamma,
                    gamma_within_weighted=float(np.sum(np.bincount(code_map[key])*gammas[ki,:len(layers['counts'])])/len(y)),
                    bins=bins, n=len(y),n_strata=len(layers['counts']),
                    singleton_strata=int((layers['counts']==1).sum()))
        rawstats.append(record)
        for li,level in enumerate(levels[key]):
            details.append(dict(**names,level=str(level),n=int(layers['counts'][li]),
                                weight=layers['weights'][li],KL_nats=layers['KL_nats'][li],
                                KL_bits=layers['KL_bits'][li],gamma=gammas[ki,li],
                                gamma_singleton_extension=bool(layers['counts'][li]==1)))
        if isinstance(key,str):
            singles[key]=values
    csv([r for r in rawstats if 'factor' in r],directory/'fd_native_statistics.csv')
    csv([r for r in rawstats if 'factor_1' in r],directory/'joint_native_statistics.csv')
    csv(details,directory/'layer_kl_and_spatial_variance.csv')
    baseline_names=('q','qs','RC_2023','BC_2026')
    ecology,interaction=[],[]
    for first,second in pairs:
        for m in baseline_names:
            s1,s2,sj=observed[first][m],observed[second][m],observed[(first,second)][m]
            kind=interaction_type(s1,s2,sj) if min(s1,s2,sj)>=0 else 'not_applicable_negative_qs'
            ecology.append(dict(factor_1=first,factor_2=second,method=m,difference=s1-s2,
                                significance_test='NOT_REQUESTED'))
            interaction.append(dict(factor_1=first,factor_2=second,method=m,single_1=s1,
                                    single_2=s2,joint=sj,interaction_type=kind,
                                    significance_test='NOT_REQUESTED'))
    csv(ecology,directory/'ed_point_estimates_no_significance.csv')
    csv(interaction,directory/'id_point_estimates_no_significance.csv')
    tests,info_null=[],{}
    for fi,factor in enumerate(FACTORS):
        rng=np.random.default_rng(seed+fi*10007)
        draws=np.empty((b,4))
        codes=code_map[factor]
        for i in range(b):
            perm=rng.permutation(codes)
            native,info_raw,_=information(perm,ybins,bins)
            q=calculate(y,perm)[1]['q']
            draws[i]=[q,native['RC_2023'],native['BC_2026'],info_raw['KL_weighted_nats']]
            progress('baseline q/RC/BC FD '+factor,i,b)
        info_null[factor]=draws
        for j,m in enumerate(('q','RC_2023','BC_2026','KL_raw_2023')):
            obs=singles[factor][m] if m!='KL_raw_2023' else information(codes,ybins,bins)[1]['KL_weighted_nats']
            exceed,p=p_add_one(draws[:,j],obs)
            tests.append(dict(factor=factor,method=m,observed=obs,B=b,exceed=exceed,
                              p_add_one=p,significant=p<alpha,permutation_scheme='city_labels_fixed_sizes'))
        # Natural-log BC control has exactly the RC_2023 FD p because H(s) is fixed.
        entropy=information(codes,ybins,bins)[1]['H_s_bits']
        obs=singles[factor]['BC_2026_nats_control']
        exceed,p=p_add_one(draws[:,1]/entropy,obs)
        tests.append(dict(factor=factor,method='BC_2026_nats_control',observed=obs,B=b,
                          exceed=exceed,p_add_one=p,significant=p<alpha,
                          permutation_scheme='city_labels_fixed_sizes'))
    np.savez_compressed(directory/'fd_information_null.npz',columns=np.array(['q','RC_2023','BC_2026','KL_raw_2023']),**info_null)
    # The all-pairs spatial baseline is intentionally not approximated by kNN.
    qsnull=spatial_permutations(y,np.stack([code_map[f] for f in FACTORS]),weights,b,seed,
                                jobs,directory/'fd_qs_null_checkpoint.npz',resume,
                                scheme=qs_scheme,allow_slow=allow_slow)
    csv(pd.DataFrame(qsnull,columns=FACTORS),directory/'fd_qs_null.csv')
    for fi,factor in enumerate(FACTORS):
        exceed,p=p_add_one(qsnull[:,fi],singles[factor]['qs'])
        tests.append(dict(factor=factor,method='qs',observed=singles[factor]['qs'],B=b,
                          exceed=exceed,p_add_one=p,significant=p<alpha,
                          permutation_scheme='independent_y_and_labels_fixed_coordinates' if qs_scheme=='both' else 'labels_only_fixed_y_coordinates'))
    csv(tests,directory/'fd_significance.csv')
    sensitivity=[]
    for k in sorted(set([bins,6,12,24,48])):
        by,_=histogram_bins(y,k)
        for factor in FACTORS:
            native,raw,_=information(code_map[factor],by,k)
            sensitivity.append(dict(factor=factor,bins=k,**native,**raw,significance_test='NOT_REQUESTED_SENSITIVITY'))
    csv(sensitivity,directory/'histogram_resolution_sensitivity.csv')
    return spatial_meta

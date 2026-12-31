"""Preliminary scale-specific classifier-input spectral and linear-probe diagnostics."""
import numpy as np
import torch

from experiments.experiment_19_confidence_sweep.common import arguments, setup, pixels, nms
from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_14_full_patches.diagnostics_core import geometry
from experiments.experiment_14_full_patches.run import write_json
from experiments.experiment_16_p3_baseline.report import truth

KINDS = ("TP", "DUP", "CLASS_FP", "BG_FP", "AMBIG")
STRIDES = (4, 8, 16, 32)


def classify(boxes, labels, gt, gt_labels):
    """Confidence-ordered one-to-one TP; distinguish unmatched near/far cases."""
    _, dist = geometry(boxes, gt)
    used = np.zeros(len(gt), bool)
    out = []
    for row, c in zip(dist, labels):
        same = (gt_labels == c) & (row <= 3.)
        free = np.flatnonzero(same & ~used)
        if len(free):
            used[free[np.argmin(row[free])]] = True
            out.append("TP")
        elif same.any():
            out.append("DUP")
        elif (row <= 3.).any():
            out.append("CLASS_FP")
        elif not len(row) or row.min() > 5.:
            out.append("BG_FP")
        else:
            out.append("AMBIG")
    return np.asarray(out)


@torch.inference_mode()
def collect(model, records, device, split):
    """Append anchor IDs as auxiliary NMS channels; assert exact replay and logits."""
    head = model.signal_head
    if tuple(int(s) for s in head.stride.tolist()) != STRIDES:
        raise ValueError("Unexpected signal strides")
    captured = {}
    handles = []
    for i, branch in enumerate(head.cv3):
        def hook(module, inputs, idx=i):
            captured[idx] = inputs[0].detach()
        handles.append(branch[-1].register_forward_pre_hook(hook))
    buckets = {}
    try:
        for j, record in enumerate(records):
            captured.clear()
            decoded = model(pixels(record, device))["signals"][0]
            if set(captured) != set(range(4)) or decoded.shape[1] != 7:
                raise RuntimeError("Unexpected classifier capture")
            feats = [captured[i].flatten(2).transpose(1,2)[0] for i in range(4)]
            lengths = [len(f) for f in feats]
            offset = np.r_[0, np.cumsum(lengths)]
            if offset[-1] != decoded.shape[-1]:
                raise RuntimeError("Anchor/feature size mismatch")
            # Verify concatenation order against every decoded class score.
            logits = torch.cat([head.cv3[i][-1](captured[i]).flatten(2)
                                for i in range(4)], dim=2)
            if not torch.allclose(logits.sigmoid(), decoded[:,4:7], atol=2e-5, rtol=1e-4):
                raise RuntimeError("Classifier score replay mismatch")
            ids = torch.arange(decoded.shape[-1], device=device, dtype=decoded.dtype).view(1,1,-1)
            tagged = nms(torch.cat([decoded, ids], dim=1))
            plain = nms(decoded)
            if tagged.shape[1] != 7 or not torch.equal(tagged[:,:6], plain):
                raise RuntimeError("Indexed NMS differs from baseline")
            a = tagged[:,6].long().cpu().numpy()
            b = tagged[:,:4].float().cpu().numpy().clip(0,256)
            s = tagged[:,4].float().cpu().numpy()
            c = tagged[:,5].long().cpu().numpy()
            keep = np.flatnonzero((s >= .25) & (b[:,2] > b[:,0]) & (b[:,3] > b[:,1]))
            keep = keep[np.argsort(-s[keep], kind="stable")]
            a,b,s,c = a[keep],b[keep],s[keep],c[keep]
            gt, labels = truth(record)
            kinds = classify(b,c,gt,labels)
            scale = np.searchsorted(offset[1:],a,side="right")
            for i in range(4):
                ix = np.flatnonzero(scale == i)
                if not len(ix):
                    continue
                local = torch.as_tensor(a[ix]-offset[i],device=device)
                f = feats[i][local].float().cpu().numpy()
                bucket = buckets.setdefault(i, [[],[],[],[],[]])
                for dst, value in zip(bucket,(f,s[ix],c[ix],kinds[ix],np.full(len(ix),j)),strict=True):
                    dst.append(value)
            if (j+1)%30 == 0 or j+1 == len(records):
                print(f"Spectral {split}: {j+1}/{len(records)}", flush=True)
    finally:
        for h in handles:
            h.remove()
    return {i: tuple(np.concatenate(v) for v in bucket) for i,bucket in buckets.items()}


def auc(y, score):
    y = np.asarray(y,bool)
    n,p = int((~y).sum()),int(y.sum())
    if not n or not p:
        return None
    order = np.argsort(score,kind="stable")
    sorted_s = score[order]
    _, starts, counts = np.unique(sorted_s,return_index=True,return_counts=True)
    ranks = np.repeat(starts+(counts+1)/2,counts)
    return float((ranks[y[order]].sum()-p*(p+1)/2)/(p*n))


def spectrum(x):
    if len(x)<2:
        return None
    x = x.astype(np.float64)
    x -= x.mean(0)
    # Feature covariance gives the squared singular values without full SVD.
    e = np.maximum(np.linalg.eigvalsh(x.T@x)[::-1],0.)
    if not e.sum():
        return None
    energy = e/e.sum()
    nz = energy[energy>0]
    return {"n":len(x),"dimension":x.shape[1],"top1":float(energy[:1].sum()),
            "top5":float(energy[:5].sum()),"top10":float(energy[:10].sum()),
            "rank90":int(np.searchsorted(np.cumsum(energy),.9)+1),
            "effective_rank":float(np.exp(-(nz*np.log(nz)).sum()))}


def probe(f, scores, y, held_f, held_s, held_y, test_f, test_s, test_y):
    """Balanced standardized ridge least-squares linear probe, fixed weighted penalty=.01."""
    def fit_eval(x,h,t):
        mu, sd = x.mean(0),x.std(0)
        sd = np.where(sd>1e-8,sd,1.)
        x,h,t = ((v-mu)/sd for v in (x,h,t))
        w = np.where(y, .5/y.sum(), .5/(~y).sum())
        # Weighted centring avoids penalizing the intercept.
        centre = (x*w[:,None]).sum(0)
        x,h,t = (v-centre for v in (x,h,t))
        beta = np.linalg.solve(x.T@(x*w[:,None]) + np.eye(x.shape[1])*.01,
                               x.T@(w*(2*y.astype(float)-1)))
        return {"held_auc":auc(held_y,h@beta),"test_auc":auc(test_y,t@beta)}
    fs,hs,ts = (v.astype(np.float64) for v in (f,held_f,test_f))
    ss,sh,st = (v.astype(np.float64).reshape(-1,1) for v in (scores,held_s,test_s))
    return {"feature":fit_eval(fs,hs,ts),"confidence_only":fit_eval(ss,sh,st),
            "feature_plus_confidence":fit_eval(np.c_[fs,ss],np.c_[hs,sh],np.c_[ts,st])}


def analysis(valid,test,n_valid):
    rng = np.random.default_rng(42)
    ids = rng.permutation(n_valid)
    fit_ids = ids[:int(.75*n_valid)]
    result = {}
    for i in range(4):
        if i not in valid:
            continue
        f,s,c,k,img = valid[i]
        tf,ts,tc,tk,ti = test.get(i,(np.empty((0,f.shape[1])),np.empty(0),np.empty(0,int),np.empty(0,str),np.empty(0,int)))
        fit = np.isin(img,fit_ids)
        scale = {}
        for ci,cls in enumerate(CLASS_NAMES):
            group = {"counts":{kind:{"fit":int((fit&(c==ci)&(k==kind)).sum()),
                                    "held":int((~fit&(c==ci)&(k==kind)).sum()),
                                    "test":int(((tc==ci)&(tk==kind)).sum())} for kind in KINDS},
                     "spectra_fit":{kind:spectrum(f[fit&(c==ci)&(k==kind)]) for kind in KINDS[:-1]},
                     "probes":{}}
            for kind in KINDS[1:-1]:
                a = fit&(c==ci)&np.isin(k,("TP",kind))
                b = ~fit&(c==ci)&np.isin(k,("TP",kind))
                d = (tc==ci)&np.isin(tk,("TP",kind))
                y,hy,ty = k[a]==kind,k[b]==kind,tk[d]==kind
                if min(y.sum(),(~y).sum(),hy.sum(),(~hy).sum()) < 10:
                    group["probes"][kind] = {"skipped":"fewer than 10 examples per outcome in fit or held"}
                    continue
                group["probes"][kind] = probe(f[a],s[a],y,f[b],s[b],hy,tf[d],ts[d],ty)
            scale[cls] = group
            print(f"P{2+i} {cls}: {group['counts']} probes={group['probes']}",flush=True)
        result[f"P{2+i}"] = scale
    return {"fit_image_indices":sorted(fit_ids.tolist()),"held_image_indices":sorted(ids[int(.75*n_valid):].tolist()),
            "scales":result}


def main(argv=None):
    args = arguments(__doc__, "runs/experiment_20_spectral_probe", argv)
    model,splits,device,meta = setup(args)
    valid = collect(model,splits["valid"],device,"Validation")
    test = collect(model,splits["test"],device,"Test")
    results = analysis(valid,test,len(splits["valid"]))
    args.run_root.mkdir(parents=True,exist_ok=True)
    write_json(args.run_root/"metrics.json",{**meta,"experiment":20,"confidence":.25,
        "features":"input to final 1x1 classification convolution; separate P2/P3/P4/P5",
        "matching":"TP nearest unmatched same class <=3px; DUP same class <=3px already matched; CLASS_FP other class <=3px; BG_FP nearest >5px; otherwise AMBIG",
        "probe":"balanced ridge least squares, fixed .01 penalty on weighted mean loss; FP positive; no test fitting",
        "caveat":"FP labels relative to available clinical annotations; not verified visual background. Validation used for checkpoint selection. Patch-disjoint, not specimen-disjoint. Exploratory test transfer.",
        **results})


if __name__ == "__main__":
    main()

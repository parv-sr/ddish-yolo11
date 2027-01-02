"""Confidence-ordered matching diagnostics, independent of model architecture."""
from collections import Counter

import numpy as np

from experiments.experiment_14_full_patches.diagnostics_core import geometry
from experiments.experiment_20_spectral_probe.run import classify, KINDS


def match_any(quality, threshold, scores, distance=False):
    """Return predicted->GT indices, -1 unmatched, ignoring class."""
    quality = np.asarray(quality)
    if quality.shape[0] != len(scores):
        raise ValueError("Quality/score size mismatch")
    used = np.zeros(quality.shape[1], bool)
    paired = np.full(len(scores), -1, int)
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        row = quality[i]
        good = np.flatnonzero(~used & ((row <= threshold) if distance else (row >= threshold)))
        if len(good):
            j = good[np.argmin(row[good]) if distance else np.argmax(row[good])]
            paired[i] = j
            used[j] = True
    return paired


def ratio(n, d):
    return float(n / d) if d else None


def confusion_dict(matrix, rows, cols):
    return {r: {c: int(matrix[i, j]) for j,c in enumerate(cols)} for i,r in enumerate(rows)}


class MaskAudit:
    """Separate shape localization from label agreement at fixed confidence."""
    def __init__(self, names):
        self.names = tuple(names)
        n = len(names)
        self.matrix = np.zeros((n+1,n+1), np.int64)
        self.gt = np.zeros(n, np.int64)
        self.pred = np.zeros(n, np.int64)
        self.gt_geometry = [Counter() for _ in names]
        self.pred_errors = [Counter() for _ in names]
        self.dice = []
        self.matched_iou = []

    def update(self, iou, scores, classes, labels):
        n = len(self.names)
        self.gt += np.bincount(labels, minlength=n)
        self.pred += np.bincount(classes, minlength=n)
        paired = match_any(iou, .5, scores)
        matched_gt = np.zeros(len(labels), bool)
        for i,j in enumerate(paired):
            c = classes[i]
            if j >= 0:
                self.matrix[labels[j],c] += 1
                matched_gt[j] = True
                v = float(iou[i,j])
                self.matched_iou.append(v)
                self.dice.append(2*v/(1+v))
            else:
                self.matrix[n,c] += 1
        for j,c in enumerate(labels):
            if not matched_gt[j]:
                self.matrix[c,n] += 1
            best = float(iou[:,j].max()) if len(scores) else 0.
            bucket = "has_iou50_candidate" if best >= .5 else "partial_overlap_iou10_to50" if best >= .1 else "no_meaningful_overlap"
            self.gt_geometry[c][bucket] += 1
        # Class-aware prediction FP categories, separate from the class-agnostic confusion.
        for c in range(n):
            pi,gi = np.flatnonzero(classes==c),np.flatnonzero(labels==c)
            same = match_any(iou[np.ix_(pi,gi)], .5, scores[pi])
            for local,i in enumerate(pi):
                row = iou[i]
                if same[local] >= 0:
                    reason = "TP"
                elif (row[gi] >= .5).any():
                    reason = "duplicate_same_class"
                elif (row >= .5).any():
                    reason = "wrong_class_at_iou50"
                elif len(row) and row.max() >= .1:
                    reason = "partial_overlap_iou10_to50"
                else:
                    reason = "no_meaningful_overlap"
                self.pred_errors[c][reason] += 1

    def finish(self):
        n = len(self.names)
        m = self.matrix
        matched = int(m[:n,:n].sum())
        gt,pred = int(self.gt.sum()),int(self.pred.sum())
        assert np.array_equal(m[:n,:].sum(axis=1),self.gt)
        assert np.array_equal(m[:,:n].sum(axis=0),self.pred)
        p,r = ratio(matched,pred),ratio(matched,gt)
        keys = ("TP","duplicate_same_class","wrong_class_at_iou50","partial_overlap_iou10_to50","no_meaningful_overlap")
        return {
            "class_agnostic_localization": {"gt":gt,"pred":pred,"matched":matched,
                "precision":p,"recall":r,"f1":ratio(2*matched,gt+pred),
                "mean_matched_iou":float(np.mean(self.matched_iou)) if self.matched_iou else None,
                "mean_matched_dice":float(np.mean(self.dice)) if self.dice else None,
                "label_accuracy_given_match":ratio(int(np.trace(m[:n,:n])),matched)},
            "confusion_gt_rows_prediction_columns":confusion_dict(m,(*self.names,"unmatched_prediction"),(*self.names,"missed_gt")),
            "per_gt_class":{name:{"gt":int(self.gt[c]),"matched_ignoring_class":int(m[c,:n].sum()),
                "correct_label_given_match":ratio(int(m[c,c]),int(m[c,:n].sum())),
                "geometry_coverage":{k:int(self.gt_geometry[c][k]) for k in ("has_iou50_candidate","partial_overlap_iou10_to50","no_meaningful_overlap")}}
                for c,name in enumerate(self.names)},
            "per_prediction_class":{name:{"pred":int(self.pred[c]),
                "errors":{k:int(self.pred_errors[c][k]) for k in keys},
                "wrong_class_fraction_of_fp":ratio(self.pred_errors[c]["wrong_class_at_iou50"],self.pred[c]-self.pred_errors[c]["TP"])}
                for c,name in enumerate(self.names)}
        }


class SignalAudit:
    """Same FP taxonomy as Exp20, with nearest other-class confusion."""
    def __init__(self, names):
        self.names = tuple(names)
        n = len(names)
        self.gt = np.zeros(n,np.int64)
        self.counts = [Counter() for _ in names]
        self.wrong = np.zeros((n,n),np.int64)
        self.original_kinds_for_corrected_fp = [Counter() for _ in names]
        self.confidence = {name:{k:[] for k in KINDS} for name in names}

    def update(self, sig, gt, labels, original=None):
        b,s,c = sig
        self.gt += np.bincount(labels,minlength=len(self.names))
        kinds = classify(b,c,gt,labels)
        _,dist = geometry(b,gt)
        original_kinds = classify(b,c,*original) if original is not None else None
        for i,(cls,k) in enumerate(zip(c,kinds)):
            self.counts[cls][k] += 1
            self.confidence[self.names[cls]][k].append(float(s[i]))
            if k == "CLASS_FP":
                self.wrong[labels[np.argmin(dist[i])],cls] += 1
            if original_kinds is not None and k != "TP":
                self.original_kinds_for_corrected_fp[cls][original_kinds[i]] += 1
        return kinds

    def finish(self):
        out = {}
        for c,name in enumerate(self.names):
            counts = self.counts[c]
            tp = counts["TP"]
            fp = sum(counts.values())-tp
            out[name] = {"gt":int(self.gt[c]),"tp":int(tp),"fp":int(fp),"fn":int(self.gt[c]-tp),
                "errors":{k:int(counts[k]) for k in KINDS},
                "fp_breakdown_fraction":{k:ratio(counts[k],fp) for k in KINDS if k!="TP"},
                "confidence_p10_p50_p90":{k:(np.percentile(v,[10,50,90]).tolist() if v else None)
                    for k,v in self.confidence[name].items()},
                "corrected_fp_status_on_original_gt":{k:int(v) for k,v in self.original_kinds_for_corrected_fp[c].items()}}
        return {"per_class":out,"wrong_class_nearest_gt_rows_prediction_columns":confusion_dict(self.wrong,self.names,self.names)}


class GateAudit:
    """Trace original fixed-confidence corrected-GT TP/FP predictions, not rematches."""
    def __init__(self, signal_names, mask_names):
        self.signal_names = tuple(signal_names)
        self.mask_names = tuple(mask_names)
        self.fates = {c:{k:Counter() for k in ("TP","FP")} for c in signal_names}
        self.exclusion_classes = {c:{k:Counter() for k in ("TP","FP")} for c in signal_names}

    def update(self, boxes, labels, kinds, rules, masks, classes):
        xy = np.floor((boxes[:,:2]+boxes[:,2:])/2).astype(int)
        hit = np.zeros((len(boxes),len(masks)),bool)
        inside = ((xy>=0)&(xy<256)).all(axis=1)
        hit[inside] = masks[:,xy[inside,1],xy[inside,0]].T
        valid_count = hit[:,classes==0].sum(axis=1)
        for i,(c,k) in enumerate(zip(labels,kinds)):
            name = self.signal_names[c]
            kind = "TP" if k=="TP" else "FP"
            if not rules["predicted_exclusion"][i]:
                fate = "removed_by_exclusion"
                for cls in np.unique(classes[hit[i] & (classes!=0)]):
                    self.exclusion_classes[name][kind][self.mask_names[cls]] += 1
                if valid_count[i]:
                    self.fates[name][kind]["exclusion_also_inside_candidate"] += 1
            elif not rules["predicted_combined"][i]:
                fate = "outside_candidate"
            elif not rules["predicted_minimum_two_signals"][i]:
                fate = "multiple_candidate_membership" if valid_count[i]!=1 else "fewer_than_two_supported_signals"
            else:
                fate = "retained"
            self.fates[name][kind][fate] += 1

    def finish(self):
        return {"original_prediction_fates":self.fates,
                "exclusion_mask_classes_touching_removed_predictions_nonexclusive":self.exclusion_classes}

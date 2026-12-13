import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix, classification_report
from rouge_score import rouge_scorer

def classification_metrics(y_true, y_pred):
    p,r,f,_ = precision_recall_fscore_support(y_true,y_pred,average=None,labels=["negative","positive"],zero_division=0)
    return {"accuracy":accuracy_score(y_true,y_pred),"macro_f1":f1_score(y_true,y_pred,average="macro"),
            "negative_precision":p[0],"negative_recall":r[0],"negative_f1":f[0],
            "positive_precision":p[1],"positive_recall":r[1],"positive_f1":f[1],
            "confusion_matrix":confusion_matrix(y_true,y_pred,labels=["negative","positive"]).tolist()}

def rouge_scores(predictions, references):
    scorer=rouge_scorer.RougeScorer(["rouge1","rougeL"],use_stemmer=True)
    vals=[scorer.score(str(ref),str(pred)) for pred,ref in zip(predictions,references) if str(ref).strip()]
    if not vals: return {"rouge1_f":0.0,"rougeL_f":0.0}
    return {"rouge1_f":float(np.mean([v["rouge1"].fmeasure for v in vals])),
            "rougeL_f":float(np.mean([v["rougeL"].fmeasure for v in vals]))}

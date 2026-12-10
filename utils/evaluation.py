"""纯数据评估结果，供结果库与原数据处理代码共用。"""

from dataclasses import dataclass


@dataclass
class EvaluateResult:
    mae: float
    """ 平均绝对误差；单位随原始预测量。 """

    mape: float
    """ 平均绝对百分比误差；本类不转换单位，论文结果 CSV 使用百分数，预测评估沿用比例。 """

    rmse: float
    """ 均方根误差；单位随原始预测量。 """

    def get(self, metric):
        """按指标字段名取值。"""
        return getattr(self, metric)

    @staticmethod
    def from_predictions(y_pred, y_true, verbose=False):
        """显式评估预测值时才加载原有张量指标实现，MAPE 返回比例。"""
        from .metrics import evaluate_average
        mae, mape, rmse = evaluate_average(y_pred, y_true, verbose=verbose)
        return EvaluateResult(mae=mae, mape=mape, rmse=rmse)

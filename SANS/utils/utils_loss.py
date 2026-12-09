import torch
import torch.nn.functional as F
import torch.nn as nn

class PaPiLoss(nn.Module):
    def __init__(self, predicted_score_cls, pseudo_label_weight=0.99):
        super().__init__()
        self.predicted_score_cls1 = predicted_score_cls
        self.predicted_score_cls2 = predicted_score_cls

        self.init_predicted_score_cls = predicted_score_cls.detach()

        self.pseudo_label_weight = pseudo_label_weight

    def set_alpha(self, epoch, args):
        self.alpha = min((epoch / 10) * args.alpha_weight, args.alpha_weight)

    def set_pseudo_label_weight(self, epoch, args):
        start = args.pseudo_label_weight_range[0]
        end = args.pseudo_label_weight_range[1]
        self.pseudo_label_weight = 1. * epoch / args.epochs * (end - start) + start

    def update_weight_byclsout1(self, cls_predicted_score, batch_index, batch_partial_Y):
        with torch.no_grad():
            y_pred_raw_probas = torch.softmax(cls_predicted_score, dim=1)

            revisedY_raw = batch_partial_Y.clone()
            revisedY_raw = revisedY_raw * y_pred_raw_probas
            revisedY_raw = revisedY_raw / revisedY_raw.sum(dim=1).repeat(cls_predicted_score.shape[-1], 1).transpose(0,
                                                                                                                     1)

            cls_pseudo_label = revisedY_raw.detach()

            self.predicted_score_cls1[batch_index, :] = self.pseudo_label_weight * self.predicted_score_cls1[
                batch_index, :] + \
                                                        (1 - self.pseudo_label_weight) * cls_pseudo_label
            # self.predicted_score_cls1[batch_index, :] = self.predicted_score_cls1[batch_index, :]/self.predicted_score_cls1[batch_index, :].sum(1, keepdim=True)

    def update_weight_byclsout1_alim(self, cls_pseudo_label, batch_index):
        with torch.no_grad():
            self.predicted_score_cls1[batch_index, :] = self.pseudo_label_weight * self.predicted_score_cls1[
                batch_index, :] + \
                                                        (1 - self.pseudo_label_weight) * cls_pseudo_label

    def forward(self, cls_out1, cls_out2, logits_prot1, logits_prot2, logits_prot_1_mix, logits_prot_2_mix, idx_rp,
                Lambda, index, args, sim_criterion):
        y_pred_1_probas = torch.softmax(cls_out1, dim=1)

        prot_pred_1_mix_probas_log = torch.log_softmax(torch.div(logits_prot_1_mix, args.tau_proto), dim=1)
        prot_pred_2_mix_probas_log = torch.log_softmax(torch.div(logits_prot_2_mix, args.tau_proto), dim=1)

        soft_positive_label_target1 = self.predicted_score_cls1[index, :].clone().detach()
        soft_positive_label_target1_rp = self.predicted_score_cls1[index[idx_rp], :].clone().detach()

        cls_loss_all_1 = soft_positive_label_target1 * torch.log(y_pred_1_probas)
        cls_loss_1 = - ((cls_loss_all_1).sum(dim=1)).mean()

        sim_loss_2_1 = Lambda * sim_criterion(prot_pred_1_mix_probas_log, soft_positive_label_target1) + \
                       (1 - Lambda) * sim_criterion(prot_pred_1_mix_probas_log, soft_positive_label_target1_rp)

        sim_loss_2_2 = Lambda * sim_criterion(prot_pred_2_mix_probas_log, soft_positive_label_target1) + \
                       (1 - Lambda) * sim_criterion(prot_pred_2_mix_probas_log, soft_positive_label_target1_rp)

        sim_loss_2 = sim_loss_2_1 + sim_loss_2_2

        return cls_loss_1, sim_loss_2, self.alpha


    
### PiCO+ Loss

def ce_loss(outputs, targets, sel=None):
    targets = targets.detach()
    logsm_outputs = F.log_softmax(outputs, dim=1)
    final_outputs = logsm_outputs * targets
    loss_vec = - (final_outputs).sum(dim=1)
    if sel is None:
        average_loss = loss_vec.mean()
    else:
        average_loss = loss_vec[sel].mean()
    # take mean on selected examples
    return loss_vec, average_loss


class partial_loss(nn.Module):
    def __init__(self, confidence, conf_ema_m=0.99):
        super().__init__()
        self.confidence = confidence
        self.conf_ema_m = conf_ema_m
        self.num_class = confidence.shape[1]

    def set_conf_ema_m(self, args, epoch):
        start = args.conf_ema_range[0]
        end = args.conf_ema_range[1]
        self.conf_ema_m = 1. * epoch / args.epochs * (end - start) + start

    def forward(self, outputs, index, is_rel=None):
        confidence = self.confidence[index, :]
        loss_vec, _ = ce_loss(outputs, confidence)
        if is_rel is None:
            average_loss = loss_vec.mean()
        else:
            average_loss = loss_vec[is_rel].mean()
        # take mean on selected examples
        return average_loss

    def confidence_update(self, temp_un_conf, batch_index, batchY):
        with torch.no_grad():
            # update within candidate labels
            _, prot_pred = (temp_un_conf * batchY).max(dim=1)
            pseudo_label = F.one_hot(prot_pred, self.num_class).float().cuda().detach()
            self.confidence[batch_index, :] = self.conf_ema_m * self.confidence[batch_index, :] \
                                              + (1 - self.conf_ema_m) * pseudo_label
        return None


class SupConLoss(nn.Module):
    """Following Supervised Contrastive Learning:
        https://arxiv.org/pdf/2004.11362.pdf."""

    def __init__(self, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, mask=None, batch_size=-1, weights=None):
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if mask is not None:
            # SupCon loss (Partial Label Mode)
            mask = mask.float().detach().to(device)
            # compute logits
            anchor_dot_contrast = torch.div(
                torch.matmul(features[:batch_size], features.T),
                self.temperature)
            # for numerical stability
            logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
            logits = anchor_dot_contrast - logits_max.detach()

            # mask-out self-contrast cases
            logits_mask = torch.scatter(
                torch.ones_like(mask),
                1,
                torch.arange(batch_size).view(-1, 1).to(device),
                0
            )
            mask = mask * logits_mask

            # compute log_prob
            exp_logits = torch.exp(logits) * logits_mask
            log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

            # compute mean of log-likelihood over positive
            mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

            # loss
            loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
            if weights is None:
                loss = loss.mean()
            else:
                weights = weights.detach()
                loss = (loss * weights).mean()
        else:
            # MoCo loss (unsupervised)
            # compute logits
            # Einstein sum is more intuitive
            # positive logits: Nx1
            q = features[:batch_size]
            k = features[batch_size:batch_size * 2]
            queue = features[batch_size * 2:]
            l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
            # negative logits: NxK
            l_neg = torch.einsum('nc,kc->nk', [q, queue])
            # logits: Nx(1+K)
            logits = torch.cat([l_pos, l_neg], dim=1)

            # apply temperature
            logits /= self.temperature

            # labels: positive key indicators
            labels = torch.zeros(logits.shape[0], dtype=torch.long).cuda()
            loss = F.cross_entropy(logits, labels)

        return loss



def cc_loss(outputs, partialY):
    sm_outputs = F.softmax(outputs, dim=1)
    final_outputs = sm_outputs * partialY
    average_loss = - torch.log(final_outputs.sum(dim=1)).mean()
    return average_loss


class CC_Loss(nn.Module):
    def __init__(self):
        super(CC_Loss, self).__init__()

    def forward(self, outputs, partialY):
        sm_outputs = F.softmax(outputs, dim=1)
        final_outputs = sm_outputs * partialY
        average_loss = - torch.log(final_outputs.sum(dim=1)).mean()
        return average_loss


def rc_loss(outputs, confidence, index):
    logsm_outputs = F.log_softmax(outputs, dim=1)
    final_outputs = logsm_outputs * confidence[index, :]
    average_loss = - ((final_outputs).sum(dim=1)).mean()
    return average_loss


class RC_Loss(nn.Module):
    def __init__(self, target, pseudo_label_weight=0.99):
        super().__init__()
        self.confidence = target
        self.pseudo_label_weight=pseudo_label_weight


    def set_pseudo_label_weight(self, epoch, args):
        start = args.pseudo_label_weight_range[0]
        end = args.pseudo_label_weight_range[1]
        self.pseudo_label_weight = 1. * epoch / args.epochs * (end - start) + start


    def update_weight_byclsout1(self, cls_predicted_score, batch_index, batch_partial_Y):
        with torch.no_grad():
            y_pred_raw_probas = torch.softmax(cls_predicted_score, dim = 1)

            revisedY_raw = batch_partial_Y.clone()
            revisedY_raw = revisedY_raw * y_pred_raw_probas
            revisedY_raw = revisedY_raw / revisedY_raw.sum(dim = 1).repeat(cls_predicted_score.shape[-1], 1).transpose(0, 1)

            cls_pseudo_label = revisedY_raw.detach()

            self.confidence[batch_index, :] = self.pseudo_label_weight * self.confidence[batch_index, :] + \
                                              (1 - self.pseudo_label_weight) * cls_pseudo_label


    def forward(self, outputs, index):
        logsm_outputs = F.log_softmax(outputs, dim=1)
        final_outputs = logsm_outputs * self.confidence[index, :]
        average_loss = - ((final_outputs).sum(dim=1)).mean()
        return average_loss


def lwc_loss(outputs, partialY, confidence, index, lw_weight, lw_weight0, epoch_ratio):
    device = outputs.device

    onezero = torch.zeros(outputs.shape[0], outputs.shape[1])
    onezero[partialY > 0] = 1
    counter_onezero = 1 - onezero
    onezero = onezero.to(device)
    counter_onezero = counter_onezero.to(device)

    sm_outputs = F.softmax(outputs, dim=1)

    sig_loss1 = - torch.log(sm_outputs + 1e-8)
    l1 = confidence[index, :] * onezero * sig_loss1
    average_loss1 = torch.sum(l1) / l1.size(0)

    sig_loss2 = - torch.log(1 - sm_outputs + 1e-8)
    l2 = confidence[index, :] * counter_onezero * sig_loss2
    average_loss2 = torch.sum(l2) / l2.size(0)

    average_loss = lw_weight0 * average_loss1 + lw_weight * average_loss2
    return average_loss, average_loss1, lw_weight * average_loss2


class LWS_Loss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.label_confidence = target

    def lws_loss(self, outputs, partialY, index):
        device = "cuda" if outputs.is_cuda else "cpu"
        onezero = torch.zeros(outputs.shape[0], outputs.shape[1])
        onezero[partialY > 0] = 1
        counter_onezero = 1 - onezero
        onezero = onezero.to(device)
        counter_onezero = counter_onezero.to(device)
        sig_loss1 = 0.5 * torch.ones(outputs.shape[0], outputs.shape[1])
        sig_loss1 = sig_loss1.to(device)
        sig_loss1[outputs < 0] = 1 / (1 + torch.exp(outputs[outputs < 0]))
        sig_loss1[outputs > 0] = torch.exp(-outputs[outputs > 0]) / (
                1 + torch.exp(-outputs[outputs > 0]))
        l1 = self.label_confidence[index, :] * onezero * sig_loss1
        average_loss1 = torch.sum(l1) / l1.size(0)
        sig_loss2 = 0.5 * torch.ones(outputs.shape[0], outputs.shape[1])
        sig_loss2 = sig_loss2.to(device)
        sig_loss2[outputs > 0] = 1 / (1 + torch.exp(-outputs[outputs > 0]))
        sig_loss2[outputs < 0] = torch.exp(
            outputs[outputs < 0]) / (1 + torch.exp(outputs[outputs < 0]))
        l2 = self.label_confidence[index, :] * counter_onezero * sig_loss2
        average_loss2 = torch.sum(l2) / l2.size(0)
        average_loss = average_loss1 + self.hparams["lw_weight"] * average_loss2
        return average_loss

    def confidence_update(self, batchX, batchY, batch_index):
        with torch.no_grad():
            device = "cuda" if batch_index.is_cuda else "cpu"
            batch_outputs = self.predict(batchX)
            sm_outputs = F.softmax(batch_outputs, dim=1)
            onezero = torch.zeros(sm_outputs.shape[0], sm_outputs.shape[1])
            onezero[batchY > 0] = 1
            counter_onezero = 1 - onezero
            onezero = onezero.to(device)
            counter_onezero = counter_onezero.to(device)
            new_weight1 = sm_outputs * onezero
            new_weight1 = new_weight1 / (new_weight1 + 1e-8).sum(dim=1).repeat(
                self.label_confidence.shape[1], 1).transpose(0, 1)
            new_weight2 = sm_outputs * counter_onezero
            new_weight2 = new_weight2 / (new_weight2 + 1e-8).sum(dim=1).repeat(
                self.label_confidence.shape[1], 1).transpose(0, 1)
            new_weight = new_weight1 + new_weight2
            self.label_confidence[batch_index, :] = new_weight


class Proden_loss(nn.Module):
    def __init__(self, target, pseudo_label_weight=0.99):
        super().__init__()
        self.confidence = target
        self.pseudo_label_weight = pseudo_label_weight

    def forward(self, output1, index, update_target=True):
        output = F.softmax(output1, dim=1)
        target = self.confidence[index, :]
        l = target * torch.log(output)
        loss = (-torch.sum(l)) / l.size(0)
        if update_target:
            revisedY = target.clone()
            revisedY[revisedY > 0] = 1
            revisedY = revisedY * output
            revisedY = revisedY / revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1)

            new_target = revisedY

            self.confidence[index, :] = new_target.detach()

        return loss

    def set_pseudo_label_weight(self, epoch, args):
        start = args.pseudo_label_weight_range[0]
        end = args.pseudo_label_weight_range[1]
        self.pseudo_label_weight = 1. * epoch / args.epochs * (end - start) + start


    def update_weight_byclsout1(self, cls_predicted_score, batch_index, batch_partial_Y):
        with torch.no_grad():
            y_pred_raw_probas = torch.softmax(cls_predicted_score, dim = 1)

            revisedY_raw = batch_partial_Y.clone()
            revisedY_raw = revisedY_raw * y_pred_raw_probas
            revisedY_raw = revisedY_raw / revisedY_raw.sum(dim = 1).repeat(cls_predicted_score.shape[-1], 1).transpose(0, 1)

            cls_pseudo_label = revisedY_raw.detach()

            self.confidence[batch_index, :] = self.pseudo_label_weight * self.confidence[batch_index, :] + \
                                                        (1 - self.pseudo_label_weight) * cls_pseudo_label

class Proden_loss_RECORDS(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.confidence = target
        self.feat_mean = None

    def forward(self, output1, feat, model, index, update_target=True):
        output = F.softmax(output1, dim=1)
        target = self.confidence[index, :]
        l = target * torch.log(output)
        loss = (-torch.sum(l)) / l.size(0)

        if self.feat_mean is None:
            self.feat_mean = 0.1 * feat.detach().mean(0)
        else:
            self.feat_mean = 0.9 * self.feat_mean + 0.1 * feat.detach().mean(0)

        if update_target:
            bias = model.module.fc(self.feat_mean.unsqueeze(0)).detach()
            bias = F.softmax(bias, dim=1)
            logits = output1 - torch.log(bias + 1e-9)
            output = F.softmax(logits, dim=1)

            revisedY = target.clone()
            revisedY[revisedY > 0] = 1
            revisedY = revisedY * output
            revisedY = revisedY / revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1)

            new_target = revisedY

            self.confidence[index, :] = new_target.detach()

        return loss


class Proden_loss_prior(nn.Module):
    def __init__(self, target, partial_prior):
        super().__init__()
        self.confidence = target
        self.feat_mean = None
        self.partial_prior = torch.tensor(partial_prior).float().cuda()

    def forward(self, output1, index, update_target=True):
        output = F.softmax(output1, dim=1)
        target = self.confidence[index, :]
        l = target * torch.log(output)
        loss = (-torch.sum(l)) / l.size(0)

        if update_target:
            logits = output1 - torch.log(self.partial_prior + 1e-9)
            output = F.softmax(logits, dim=1)

            revisedY = target.clone()
            revisedY[revisedY > 0] = 1
            revisedY = revisedY * output
            revisedY = revisedY / revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1)

            new_target = revisedY

            self.confidence[index, :] = new_target.detach()

        return loss

    def __init__(self, target):
        super().__init__()
        self.confidence = target

    def forward(self, output_w, output_s, index, update_target=True):
        pred_s = F.softmax(output_s, dim=1)
        pred_w = F.softmax(output_w, dim=1)
        target = self.confidence[index, :]
        neg = (target == 0).float()
        sup_loss = neg * (-torch.log(1 - pred_w) - torch.log(1 - pred_s))
        sup_loss1 = torch.sum(sup_loss) / sup_loss.size(0)
        con_loss = F.kl_div(torch.log_softmax(output_w, dim=1), target, reduction='batchmean') + F.kl_div(
            torch.log_softmax(output_s, dim=1), target, reduction='batchmean')
        loss = sup_loss1 + con_loss
        if update_target:
            revisedY = target.clone()
            revisedY[revisedY > 0] = 1
            revisedY_s = revisedY * pred_s
            resisedY_w = revisedY * pred_w
            revisedY = revisedY_s * resisedY_w
            # sqr
            revisedY = torch.sqrt(revisedY)
            revisedY = revisedY / revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1)

            new_target = revisedY

            self.confidence[index, :] = new_target.detach()

        return loss


class CORR_loss(torch.nn.Module):
    def __init__(self, target):
        super().__init__()
        self.confidence = target

    def forward(self, output_w, output_s, index, update_target=True):
        pred_s = F.softmax(output_s, dim=1)
        pred_w = F.softmax(output_w, dim=1)
        target = self.confidence[index, :]
        neg = (target == 0).float()
        sup_loss = neg * (-torch.log(abs(1 - pred_w) + 1e-9) - torch.log(abs(1 - pred_s) + 1e-9))
        sup_loss1 = torch.sum(sup_loss) / sup_loss.size(0)
        con_loss = F.kl_div(torch.log_softmax(output_w, dim=1), target, reduction='batchmean') + F.kl_div(
            torch.log_softmax(output_s, dim=1), target, reduction='batchmean')
        loss = sup_loss1 + con_loss
        if update_target:
            revisedY = target.clone()
            revisedY[revisedY > 0] = 1
            revisedY_s = revisedY * pred_s
            resisedY_w = revisedY * pred_w
            revisedY = revisedY_s * resisedY_w
            # sqr
            revisedY = torch.sqrt(revisedY)
            revisedY = (revisedY) / (revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1) + 1e-9)

            new_target = revisedY

            self.confidence[index, :] = new_target.detach()

        return loss


class CORR_loss_RECORDS(nn.Module):
    def __init__(self, target, m=0.9):
        super().__init__()
        self.confidence = target
        self.init_confidence = target.clone()
        self.feat_mean = None
        self.m = m

    def forward(self, output_w, output_s, feat_w, feat_s, model, index, update_target=True):
        pred_s = F.softmax(output_s, dim=1)
        pred_w = F.softmax(output_w, dim=1)
        target = self.confidence[index, :]
        neg = (target == 0).float()
        sup_loss = neg * (-torch.log(abs(1 - pred_w) + 1e-9) - torch.log(abs(1 - pred_s) + 1e-9))
        if torch.any(torch.isnan(sup_loss)):
            print("sup_loss:nan")
        sup_loss1 = torch.sum(sup_loss) / sup_loss.size(0)
        con_loss = F.kl_div(torch.log_softmax(output_w, dim=1), target, reduction='batchmean') + F.kl_div(
            torch.log_softmax(output_s, dim=1), target, reduction='batchmean')
        if torch.any(torch.isnan(con_loss)):
            print("con_loss:nan")
        loss = sup_loss1 + con_loss

        if self.feat_mean is None:
            self.feat_mean = (1 - self.m) * ((feat_w + feat_s) / 2).detach().mean(0)
        else:
            self.feat_mean = self.m * self.feat_mean + (1 - self.m) * ((feat_w + feat_s) / 2).detach().mean(0)

        if update_target:
            bias = model.module.fc(self.feat_mean.unsqueeze(0)).detach()
            bias = F.softmax(bias, dim=1)
            logits_s = output_s - torch.log(bias + 1e-9)
            logits_w = output_w - torch.log(bias + 1e-9)
            pred_s = F.softmax(logits_s, dim=1)
            pred_w = F.softmax(logits_w, dim=1)

            # revisedY = target.clone()
            revisedY = self.init_confidence[index, :].clone()
            revisedY[revisedY > 0] = 1
            revisedY_s = revisedY * pred_s
            resisedY_w = revisedY * pred_w
            revisedY = revisedY_s * resisedY_w
            revisedY = (revisedY) / (revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1) + 1e-9)

            # sqr
            revisedY = torch.sqrt(revisedY)
            revisedY = (revisedY) / (revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1) + 1e-9)

            new_target = revisedY
            # new_target = torch.where(torch.isnan(new_target), self.init_confidence[index,:].clone(), new_target)

            self.confidence[index, :] = new_target.detach()

        return loss


class CORR_loss_RECORDS_mixup(nn.Module):
    def __init__(self, target, m=0.9, mixup=0.5):
        super().__init__()
        self.confidence = target
        self.init_confidence = target.clone()
        self.feat_mean = None
        self.m = m
        self.mixup = mixup

    def forward(self, output_w, output_s, output_w_mix, output_s_mix, feat_w, feat_s, model, index, pseudo_label_mix,
                update_target=True):
        pred_s = F.softmax(output_s, dim=1)
        pred_w = F.softmax(output_w, dim=1)
        target = self.confidence[index, :]
        neg = (target == 0).float()
        sup_loss = neg * (-torch.log(abs(1 - pred_w) + 1e-9) - torch.log(abs(1 - pred_s) + 1e-9))
        if torch.any(torch.isnan(sup_loss)):
            print("sup_loss:nan")
        sup_loss1 = torch.sum(sup_loss) / sup_loss.size(0)
        con_loss = F.kl_div(torch.log_softmax(output_w, dim=1), target, reduction='batchmean') + F.kl_div(
            torch.log_softmax(output_s, dim=1), target, reduction='batchmean')
        if update_target:
            pred_s_mix = F.softmax(output_s_mix, dim=1)
            pred_w_mix = F.softmax(output_w_mix, dim=1)
            neg2 = (pseudo_label_mix == 0).float()
            sup_loss2 = neg2 * (-torch.log(abs(1 - pred_w_mix) + 1e-9) - torch.log(abs(1 - pred_s_mix) + 1e-9))
            sup_loss_2 = torch.sum(sup_loss2) / sup_loss2.size(0)
            con_loss_2 = F.kl_div(torch.log_softmax(output_w_mix, dim=1), pseudo_label_mix,
                                  reduction='batchmean') + F.kl_div(torch.log_softmax(output_s_mix, dim=1),
                                                                    pseudo_label_mix, reduction='batchmean')
        else:
            sup_loss_2 = 0
            con_loss_2 = 0

        if torch.any(torch.isnan(con_loss)):
            print("con_loss:nan")
        loss = sup_loss1 + con_loss + self.mixup * (sup_loss_2 + con_loss_2)

        if self.feat_mean is None:
            self.feat_mean = (1 - self.m) * ((feat_w + feat_s) / 2).detach().mean(0)
        else:
            self.feat_mean = self.m * self.feat_mean + (1 - self.m) * ((feat_w + feat_s) / 2).detach().mean(0)

        if update_target:
            bias = model.head(self.feat_mean.unsqueeze(0)).detach()
            bias = F.softmax(bias, dim=1)
            logits_s = output_s - torch.log(bias + 1e-9)
            logits_w = output_w - torch.log(bias + 1e-9)
            pred_s = F.softmax(logits_s, dim=1)
            pred_w = F.softmax(logits_w, dim=1)

            # revisedY = target.clone()
            revisedY = self.init_confidence[index, :].clone()
            revisedY[revisedY > 0] = 1
            revisedY_s = revisedY * pred_s
            resisedY_w = revisedY * pred_w
            revisedY = revisedY_s * resisedY_w
            revisedY = (revisedY) / (revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1) + 1e-9)

            # sqr
            revisedY = torch.sqrt(revisedY)
            revisedY = (revisedY) / (revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1) + 1e-9)

            new_target = revisedY

            self.confidence[index, :] = new_target.detach()

        return loss


class CORR_RECORDS(nn.Module):
    def __init__(self, target, m=0.9, mixup=0.5):
        super().__init__()
        self.confidence = target
        self.init_confidence = target.clone()
        self.feat_mean = None
        self.m = m
        self.mixup = mixup

    def forward(self, output_w, output_s, output_w_mix, output_s_mix, feat_w, feat_s, model, index, pseudo_label_mix,
                update_target=True):
        pred_s = F.softmax(output_s, dim=1)
        pred_w = F.softmax(output_w, dim=1)
        target = self.confidence[index, :]
        neg = (target == 0).float()
        sup_loss = neg * (-torch.log(abs(1 - pred_w) + 1e-9) - torch.log(abs(1 - pred_s) + 1e-9))
        if torch.any(torch.isnan(sup_loss)):
            print("sup_loss:nan")
        sup_loss1 = torch.sum(sup_loss) / sup_loss.size(0)
        con_loss = F.kl_div(torch.log_softmax(output_w, dim=1), target, reduction='batchmean') + F.kl_div(
            torch.log_softmax(output_s, dim=1), target, reduction='batchmean')
        if update_target:
            pred_s_mix = F.softmax(output_s_mix, dim=1)
            pred_w_mix = F.softmax(output_w_mix, dim=1)
            neg2 = (pseudo_label_mix == 0).float()
            sup_loss2 = neg2 * (-torch.log(abs(1 - pred_w_mix) + 1e-9) - torch.log(abs(1 - pred_s_mix) + 1e-9))
            sup_loss_2 = torch.sum(sup_loss2) / sup_loss2.size(0)
            con_loss_2 = F.kl_div(torch.log_softmax(output_w_mix, dim=1), pseudo_label_mix,
                                  reduction='batchmean') + F.kl_div(torch.log_softmax(output_s_mix, dim=1),
                                                                    pseudo_label_mix, reduction='batchmean')
        else:
            sup_loss_2 = 0
            con_loss_2 = 0

        if torch.any(torch.isnan(con_loss)):
            print("con_loss:nan")
        loss = sup_loss1 + con_loss + self.mixup * (sup_loss_2 + con_loss_2)

        if self.feat_mean is None:
            self.feat_mean = (1 - self.m) * ((feat_w + feat_s) / 2).detach().mean(0)
        else:
            self.feat_mean = self.m * self.feat_mean + (1 - self.m) * ((feat_w + feat_s) / 2).detach().mean(0)

        if update_target:
            bias = model.head(self.feat_mean.unsqueeze(0)).detach()
            bias = F.softmax(bias, dim=1)
            logits_s = output_s - torch.log(bias + 1e-9)
            logits_w = output_w - torch.log(bias + 1e-9)
            pred_s = F.softmax(logits_s, dim=1)
            pred_w = F.softmax(logits_w, dim=1)

            # revisedY = target.clone()
            revisedY = self.init_confidence[index, :].clone()
            revisedY[revisedY > 0] = 1
            revisedY_s = revisedY * pred_s
            resisedY_w = revisedY * pred_w
            revisedY = revisedY_s * resisedY_w
            revisedY = (revisedY) / (revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1) + 1e-9)

            # sqr
            revisedY = torch.sqrt(revisedY)
            revisedY = (revisedY) / (revisedY.sum(dim=1).repeat(revisedY.size(1), 1).transpose(0, 1) + 1e-9)

            new_target = revisedY

            self.confidence[index, :] = self.m * self.confidence[index, :] + (1 - self.m) * new_target.detach()

        return loss

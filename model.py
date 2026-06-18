import torch
import torch.nn as nn

class RehabRecoveryModel(nn.Module):
    def __init__(self, input_dim=15):
        super(RehabRecoveryModel, self).__init__()
        
        # Shared representations
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Risk Head: Classification into 3 classes (0 = Low, 1 = Medium, 2 = High)
        self.risk_head = nn.Linear(32, 3)
        
        # Readiness Head: Binary Classification (0 = Not Ready, 1 = Ready)
        self.readiness_head = nn.Linear(32, 1)
        
        # Recovery Head: Regression for remaining recovery days
        self.recovery_head = nn.Linear(32, 1)
        
    def forward(self, x):
        shared_out = self.shared(x)
        
        # Outputs
        risk_logits = self.risk_head(shared_out)
        readiness_logits = self.readiness_head(shared_out)
        recovery_days = self.recovery_head(shared_out)
        
        return risk_logits, readiness_logits, recovery_days

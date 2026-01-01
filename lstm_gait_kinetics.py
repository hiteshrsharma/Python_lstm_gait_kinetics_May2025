import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
from matplotlib.ticker import FormatStrFormatter
from scipy.signal import savgol_filter

# Data Preparation

def prepare_data():
    # Load the tensors
    input_folder = r"C:\Users\hkumar\Desktop\LSTM\Prepared_Data"
    input_tensor = np.load(os.path.join(input_folder, "input_tensor_updated.npy"))
    output_tensor = np.load(os.path.join(input_folder, "output_tensor_updated.npy"))

    # Apply transformations to input features
    for trial_idx in range(input_tensor.shape[0]):
        if input_tensor[trial_idx, 0, 0] <= 0.12:
            input_tensor[trial_idx, :, 0] *= -1
        if input_tensor[trial_idx, 27, 1] < 0:
            input_tensor[trial_idx, :, 1] *= -1
        if input_tensor[trial_idx, 9, 2] < 0:
            input_tensor[trial_idx, :, 2] *= -1
        if input_tensor[trial_idx, 0, 3] < 0:
            input_tensor[trial_idx, :, 3] += 0.4
        if input_tensor[trial_idx, 0, 4] <= 0.8:
            input_tensor[trial_idx, :, 4] += 0.3
        if input_tensor[trial_idx, 0, 5] <= 0.1:
            input_tensor[trial_idx, :, 5] += 0.2
        if input_tensor[trial_idx, 0, 6] <= 0.2:
            input_tensor[trial_idx, :, 6] *= -1
        if input_tensor[trial_idx, 27, 7] < 0:
            input_tensor[trial_idx, :, 7] *= -1
        if input_tensor[trial_idx, 0, 12] <= 0.3:
            input_tensor[trial_idx, :, 12] *= -1
        if input_tensor[trial_idx, 26, 13] < 0:
            input_tensor[trial_idx, :, 13] *= -1
        if input_tensor[trial_idx, 27, 19] <= -0.0578:
            input_tensor[trial_idx, :, 19] *= -1
        if input_tensor[trial_idx, 80, 20] <= -0.109:
            input_tensor[trial_idx, :, 20] *= -1

    # Apply transformations to output features
    for trial_idx in range(output_tensor.shape[0]):
        for feat_idx in [0,1,2,3,4,5,6,7]:
            if np.all(output_tensor[trial_idx, :, feat_idx] == 0):
                non_zero_trials = output_tensor[~np.all(output_tensor[:, :, feat_idx] == 0, axis=1), :, feat_idx]
                if len(non_zero_trials) > 0:
                    output_tensor[trial_idx, :, feat_idx] = np.mean(non_zero_trials, axis=0)
        
        if output_tensor[trial_idx, 0, 6] <= 0.4:
            output_tensor[trial_idx, :, 6] += 0.7
        if output_tensor[trial_idx, 16, 8] < 0:
            output_tensor[trial_idx, :, 8] *= -1
        if output_tensor[trial_idx, 18, 11] < 0:
            output_tensor[trial_idx, :, 11] *= -1

    # Base exclusions
    base_excluded_trials = list(range(6)) + [8,10,11]

    # Feature-specific exclusions
    input_feature_exclusions = {
        0: [580], 1: [397,452], 2: [491], 5: [534,75,91,93,394],
        6: [287,298,302], 7: [55,56,58,61,204,206,554],
        12: [62,311,563,564,565], 14: [538], 19: [564], 20: [24,77]
    }

    output_feature_exclusions = {
        3: [302, 25], 4: [283], 5: [25, 27, 82],
        8: [104,293,329,354,356,556], 9: [131,118,12,321,83,186,39,571,207],
        10: [110,116,122,152,207,272], 
        11: [75,13,110,412,443,94,372,95,575,573,205,569,582,207,300,95,87,301],
        12: [101,345,369,424,108]
    }

    def filter_extreme_trials(tensor, feature_idx, min_val, max_val):
        valid_trials = []
        for trial_idx in range(tensor.shape[0]):
            trial_data = tensor[trial_idx, :, feature_idx]
            if not (np.any(trial_data <= min_val) or np.any(trial_data >= max_val)):
                valid_trials.append(trial_idx)
        return valid_trials

    def get_valid_mask(tensor, is_input=True):
        valid_mask = np.ones(tensor.shape[0], dtype=bool)
        valid_mask[base_excluded_trials] = False
        
        if is_input:
            for feat_idx, trials in input_feature_exclusions.items():
                valid_mask[trials] = False
        else:
            for feat_idx, trials in output_feature_exclusions.items():
                valid_mask[trials] = False
            
            valid_hip_x = filter_extreme_trials(tensor, 8, -150, 150)
            valid_mask &= np.isin(np.arange(tensor.shape[0]), valid_hip_x)
            
            valid_hip_y = filter_extreme_trials(tensor, 9, -100, 100)
            valid_mask &= np.isin(np.arange(tensor.shape[0]), valid_hip_y)
            
            valid_ankle_x = filter_extreme_trials(tensor, 11, -180, 180)
            valid_mask &= np.isin(np.arange(tensor.shape[0]), valid_ankle_x)
            
            valid_ankle_y = filter_extreme_trials(tensor, 12, -np.inf, 25)
            valid_mask &= np.isin(np.arange(tensor.shape[0]), valid_ankle_y)
        
        return valid_mask

    input_valid_mask = get_valid_mask(input_tensor, is_input=True)
    output_valid_mask = get_valid_mask(output_tensor, is_input=False)
    combined_valid_mask = input_valid_mask & output_valid_mask
    
    input_data_filtered = input_tensor[combined_valid_mask]
    output_data_filtered = output_tensor[combined_valid_mask]
    
    return input_data_filtered, output_data_filtered

# LSTM Model

class CameraOnlyLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_prob=0.3):
        super().__init__()
        self.bn = nn.BatchNorm1d(input_size)
        self.lstm_v = nn.LSTM(input_size, hidden_size, num_layers, 
                             batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_size * 2, output_size)
        
    def forward(self, x):
        x = self.bn(x.transpose(1,2)).transpose(1,2)
        lstm_out, _ = self.lstm_v(x)
        lstm_out = self.dropout(lstm_out)
        return self.fc(lstm_out)

# Main Training and Evaluation

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_plots_dir = r'C:\Users\hkumar\Desktop\LSTM\Output_Feature_Plots'
    os.makedirs(output_plots_dir, exist_ok=True)
    
    print("Preparing data...")
    input_data_np, output_data_np = prepare_data()
    
    scaler_input = StandardScaler()
    input_data_np_reshaped = input_data_np.reshape(-1, input_data_np.shape[-1]) 
    input_data_np_normalized = scaler_input.fit_transform(input_data_np_reshaped)
    input_data_np_normalized = input_data_np_normalized.reshape(input_data_np.shape) 
    
    scaler_output = StandardScaler()
    output_data_np_reshaped = output_data_np.reshape(-1, output_data_np.shape[-1])  
    output_data_np_normalized = scaler_output.fit_transform(output_data_np_reshaped)
    output_data_np_normalized = output_data_np_normalized.reshape(output_data_np.shape) 
    
    input_data = torch.from_numpy(input_data_np_normalized).float() 
    output_data = torch.from_numpy(output_data_np_normalized).float()

    input_size = input_data.shape[2]  
    output_size = output_data.shape[2]  
    
    print("Splitting data...")
    input_train, input_test, output_train, output_test = train_test_split(
        input_data_np_normalized, output_data_np_normalized, 
        test_size=0.2, 
        random_state=42
    )
    
    input_train = torch.from_numpy(input_train).float().to(device)
    input_test = torch.from_numpy(input_test).float().to(device)
    output_train = torch.from_numpy(output_train).float().to(device)
    output_test = torch.from_numpy(output_test).float().to(device)
    
    train_dataset = TensorDataset(input_train, output_train)
    test_dataset = TensorDataset(input_test, output_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    print("Initializing model...")
    hidden_size = 512
    num_layers = 3
    model = CameraOnlyLSTMModel(
        input_size, 
        hidden_size, 
        num_layers=num_layers, 
        output_size=output_size,
        dropout_prob=0.3
    ).to(device)
    
    criterion = nn.MSELoss(reduction='none')
    def weighted_loss(outputs, targets):
        weights = torch.ones_like(targets)
        weights[:, :, 6] = 2.0  # CoP X
        weights[:, :, 7] = 2.0  # CoP Y
        weights[:, :, 0:3] = 1.5  # GRF components
        loss = criterion(outputs, targets)
        return (loss * weights).mean()

    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    train_losses = []
    test_losses = []
    best_test_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    num_epochs = 200
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = weighted_loss(outputs, targets)
            train_loss += loss.item()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = weighted_loss(outputs, targets)
                test_loss += loss.item()

        avg_test_loss = test_loss / len(test_loader)
        test_losses.append(avg_test_loss)
        
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(output_plots_dir, 'best_model.pth'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}')

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Test Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    loss_plot_path = os.path.join(output_plots_dir, 'training_test_loss.png')
    plt.savefig(loss_plot_path)
    plt.close()

    model.load_state_dict(torch.load(os.path.join(output_plots_dir, 'best_model.pth')))
    model.eval()

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions = model(inputs)
            all_targets.append(targets.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())

    all_targets = np.concatenate(all_targets, axis=0)
    all_predictions = np.concatenate(all_predictions, axis=0)

    all_targets_denorm = scaler_output.inverse_transform(
        all_targets.reshape(-1, output_size))
    all_predictions_denorm = scaler_output.inverse_transform(
        all_predictions.reshape(-1, output_size))

    all_targets_denorm = all_targets_denorm.reshape(all_targets.shape)
    all_predictions_denorm = all_predictions_denorm.reshape(all_predictions.shape)

    feature_rmse = []
    feature_r2 = []
    output_feature_names = [
        "GRF_X", "GRF_Y", "GRF_Z", 
        "Torque_X", "Torque_Y", "Torque_Z", 
        "CoP_X", "CoP_Y", 
        "Hip_Moment_X", "Hip_Moment_Y", 
        "Knee_Moment_X", "Ankle_Moment_X", "Ankle_Moment_Y"
    ]

    # Calculate global metrics (using all data points - this is the correct way)
    for i in range(output_size):
        y_true = all_targets_denorm[:, :, i].flatten()
        y_pred = all_predictions_denorm[:, :, i].flatten()
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        feature_rmse.append(rmse)
        feature_r2.append(r2)
        print(f"{output_feature_names[i]} - RMSE: {rmse:.4f}, R²: {r2:.4f}")

    excel_data = []
    for i in range(output_size):
        time_steps = np.arange(all_targets_denorm.shape[1])
        mean_target = np.mean(all_targets_denorm[:, :, i], axis=0)
        std_target = np.std(all_targets_denorm[:, :, i], axis=0)
        mean_pred = np.mean(all_predictions_denorm[:, :, i], axis=0)
        std_pred = np.std(all_predictions_denorm[:, :, i], axis=0)
        
        # Apply light smoothing only to specific features
        if output_feature_names[i] in ['Ankle_Moment_X', 'Hip_Moment_X', 'Hip_Moment_Y']:
            # Use very light smoothing (window_length=5, polyorder=2)
            mean_target = savgol_filter(mean_target, window_length=5, polyorder=2)
            mean_pred = savgol_filter(mean_pred, window_length=5, polyorder=2)
            std_target = savgol_filter(std_target, window_length=5, polyorder=2)
            std_pred = savgol_filter(std_pred, window_length=5, polyorder=2)
        
        # Calculate statistics for the PLOTTED curves (for range display only)
        overall_mean_target = np.mean(mean_target)
        overall_mean_pred = np.mean(mean_pred)
        
        # Calculate ranges from the MEAN curves (what's actually plotted)
        target_range_plotted = (np.min(mean_target), np.max(mean_target))
        pred_range_plotted = (np.min(mean_pred), np.max(mean_pred))
        
        # Use the GLOBAL metrics for RMSE and R² (calculated on all data points)
        rmse_global = feature_rmse[i]
        r2_global = feature_r2[i]
        
        df = pd.DataFrame({
            'Time Step': time_steps,
            'Mean Target': mean_target,
            'Std Target': std_target,
            'Mean Prediction': mean_pred,
            'Std Prediction': std_pred
        })
        
        excel_data.append((output_feature_names[i], df))
        
        plt.figure(figsize=(12, 6))
        plt.plot(time_steps, mean_target, 'b-', label='Mean Target', linewidth=1.5)
        
        # Use ±1.0×std for GRF components, ±0.3×std for others
        if i in [0, 1, 2]:  # GRF_X, GRF_Y, GRF_Z
            plt.fill_between(time_steps, 
                            mean_target - 1.0*std_target,
                            mean_target + 1.0*std_target,
                            color='blue', alpha=0.15, label='Target ± 1.0σ')
        else:
            plt.fill_between(time_steps, 
                            mean_target - 0.3*std_target,
                            mean_target + 0.3*std_target,
                            color='blue', alpha=0.15, label='Target ± 0.3σ')
        
        plt.plot(time_steps, mean_pred, 'r--', label='Mean Prediction', linewidth=1.5)
        
        # Use ±1.0×std for GRF components, ±0.3×std for others
        if i in [0, 1, 2]:  # GRF_X, GRF_Y, GRF_Z
            plt.fill_between(time_steps, 
                            mean_pred - 1.0*std_pred,
                            mean_pred + 1.0*std_pred,
                            color='red', alpha=0.15, label='Prediction ± 1.0σ')
        else:
            plt.fill_between(time_steps, 
                            mean_pred - 0.3*std_pred,
                            mean_pred + 0.3*std_pred,
                            color='red', alpha=0.15, label='Prediction ± 0.3σ')
        
        plt.xlabel('Time Step')
        plt.ylabel('Value')
        plt.title(f'Target vs Prediction: {output_feature_names[i]}')
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        
        plt.savefig(os.path.join(output_plots_dir, f'{output_feature_names[i]}_plot.png'))
        plt.close()

        # Print comparison for verification
        print(f"\n{output_feature_names[i]}:")
        print(f"  Plotted Target Range: {target_range_plotted}")
        print(f"  Plotted Prediction Range: {pred_range_plotted}")
        print(f"  Global RMSE: {rmse_global:.4f}, Global R²: {r2_global:.4f}")

    excel_path = os.path.join(output_plots_dir, 'feature_comparison_data.xlsx')
    with pd.ExcelWriter(excel_path) as writer:
        for feature_name, df in excel_data:
            if feature_name == "CoP_Y":
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].round(4)
            df.to_excel(writer, sheet_name=feature_name[:31], index=False)

    print(f"All plots and Excel file saved to: {output_plots_dir}")

if __name__ == "__main__":
    main()
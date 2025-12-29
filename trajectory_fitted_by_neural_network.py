import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


class SphericalCircleNet(nn.Module):

    def __init__(self, hidden_dim=64, use_spherical_coords=False):
        super().__init__()
        self.use_spherical_coords = use_spherical_coords

        if use_spherical_coords:
            #  (r, theta, phi)
            input_dim = 3
        else:
            # (x, y, z)
            input_dim = 3

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # output：normal vector (3) + angle parameter (1)
        self.fc_normal = nn.Linear(hidden_dim, 3)
        self.fc_angle = nn.Linear(hidden_dim, 1)

    def forward(self, points):
        """
        input: points (B, 3) coordinate
        output: normal (3), cos_theta (1)
        """
        features = self.encoder(points)

        # normal vector
        normal = self.fc_normal(features)
        normal = normal.mean(dim=0)  # batch
        normal = nn.functional.normalize(normal, dim=0)

        # (cos(theta))
        cos_theta = torch.tanh(self.fc_angle(features).mean())

        return normal, cos_theta


class SphericalCircleData:

    @staticmethod
    def cal_coordinate_dict():
        # 创建字典
        coordinate_dict = {}
        count = 1
        for i in range(12):
            for j in range(10):
                x = np.sin(np.pi * (9 - j) / 11.0) * np.cos(np.pi / 6 * i)
                y = np.sin(np.pi * (9 - j) / 11.0) * np.sin(np.pi / 6 * i)
                z = np.cos(np.pi * (9 - j) / 11.0)
                if i == 9:
                    if j < 8:
                        coordinate_dict[count] = [x, y, z]
                    elif j == 8:
                        coordinate_dict[count] = [0, 0, 1]
                elif i % 2 == 0:
                    if j < 9:
                        coordinate_dict[count] = [x, y, z]
                else:
                    if j < 8:
                        coordinate_dict[count] = [x, y, z]
                count += + 1

        return coordinate_dict

    @staticmethod
    def cartesian_to_spherical(points):
        """Cartesian coordinates to spherical coordinates"""
        r = np.linalg.norm(points, axis=1)
        theta = np.arccos(points[:, 2] / r)
        phi = np.arctan2(points[:, 1], points[:, 0])
        return np.column_stack([r, theta, phi])


class SphericalCircleLoss(nn.Module):
    """Loss function"""

    @staticmethod
    def point_to_circle_distance(points, normal, cos_theta, radius=1.0):

        dot_products = torch.matmul(points, normal.unsqueeze(1)).squeeze()

        angular_distances = torch.acos(torch.clamp(dot_products / radius, -1.0, 1.0))
        circle_angle = torch.acos(torch.clamp(cos_theta, -1.0, 1.0))
        spherical_distances = torch.abs(angular_distances - circle_angle)

        return spherical_distances

    def forward(self, points, normal, cos_theta, weight_planar=1.0, weight_spherical=1.0):

        points_norm = nn.functional.normalize(points, dim=1)

        dot_products = torch.matmul(points_norm, normal.unsqueeze(1)).squeeze()
        planar_loss = torch.var(dot_products)

        distances = self.point_to_circle_distance(points_norm, normal, cos_theta)
        spherical_loss = torch.mean(distances ** 2)

        normal_reg = torch.abs(torch.norm(normal) - 1.0)

        angle_reg = torch.clamp(cos_theta.abs() - 0.99, min=0.0) ** 2

        total_loss = (weight_planar * planar_loss +
                      weight_spherical * spherical_loss +
                      0.01 * normal_reg + 0.01 * angle_reg)

        return {
            'total': total_loss,
            'planar': planar_loss,
            'spherical': spherical_loss,
            'normal_reg': normal_reg,
            'angle_reg': angle_reg
        }


class SphericalCircleTrainer:
    """trainer"""

    def __init__(self, model, learning_rate=0.01):
        self.model = model
        self.criterion = SphericalCircleLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=50, factor=0.5
        )

    def train_epoch(self, points_tensor, clip_grad=1.0):

        self.model.train()
        self.optimizer.zero_grad()

        normal, cos_theta = self.model(points_tensor)

        loss_dict = self.criterion(points_tensor, normal, cos_theta)

        loss_dict['total'].backward()

        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)

        self.optimizer.step()

        return {k: v.item() for k, v in loss_dict.items()}

    def fit(self, points, epochs=1000, batch_size=None, verbose=True):

        points_tensor = torch.FloatTensor(points)

        if batch_size is None or batch_size >= len(points):
            batch_size = len(points)

        history = {
            'total_loss': [],
            'planar_loss': [],
            'spherical_loss': [],
            'normal': [],
            'cos_theta': []
        }

        for epoch in range(epochs):
            indices = torch.randperm(len(points_tensor))

            epoch_losses = {'total': 0, 'planar': 0, 'spherical': 0}

            for i in range(0, len(points_tensor), batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_points = points_tensor[batch_indices]

                losses = self.train_epoch(batch_points)

                for key in epoch_losses:
                    epoch_losses[key] += losses[key]

            num_batches = len(points_tensor) // batch_size
            for key in epoch_losses:
                epoch_losses[key] /= num_batches

            history['total_loss'].append(epoch_losses['total'])
            history['planar_loss'].append(epoch_losses['planar'])
            history['spherical_loss'].append(epoch_losses['spherical'])

            self.scheduler.step(epoch_losses['total'])

            with torch.no_grad():
                normal, cos_theta = self.model(points_tensor)
                history['normal'].append(normal.detach().numpy().copy())
                history['cos_theta'].append(cos_theta.item())

            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch:4d}: Total Loss = {epoch_losses['total']:.6f}, "
                      f"Planar = {epoch_losses['planar']:.6f}, "
                      f"Spherical = {epoch_losses['spherical']:.6f}, "
                      f"cosθ = {cos_theta.item():.4f}")

        return history

def main_example():
    coordinate_dict = SphericalCircleData.cal_coordinate_dict()
    # vertical data
    data1_points = [7, 8, 17, 18, 27, 28, 37, 38, 47, 48, 57, 58, 68, 69, 78, 88, 98, 108, 109, 118]
    # tilt data
    data2_points = [89, 109, 117, 118, 6, 7, 8, 9, 15, 16, 24, 25, 35, 36, 46, 47, 48, 49, 57, 58, 99, 69]
    points_coordinate = [coordinate_dict[key] for key in data1_points if key in coordinate_dict]
    points_coordinate = np.array(points_coordinate)
    # 1. create and train the model
    print("\n1. create and train the model...")
    model = SphericalCircleNet(hidden_dim=128)
    trainer = SphericalCircleTrainer(model, learning_rate=0.01)

    history = trainer.fit(points_coordinate, epochs=1000, batch_size=64, verbose=True)

    print("\n2. evaluating results...")
    with torch.no_grad():
        points_tensor = torch.FloatTensor(points_coordinate)
        pred_normal, pred_cos_theta = model(points_tensor)
        print(f"predicted normal vector: {pred_normal.numpy()}")
        print(f"predicted cosθ: {pred_cos_theta.item():.4f}")

    # 3. visualization
    print("\n3. visualizing...")

    # training history
    fig1 = SphericalCircleVisualizer.plot_training_history(history)
    fig1.suptitle("training history", fontsize=16, y=1.02)

    # # fit results
    fig2 = SphericalCircleVisualizer.plot_sphere_and_circle(
        points_coordinate,
        pred_normal.numpy(),
        pred_cos_theta.item(),
        title=f"neural network fit result"
    )

    plt.show()

    return model, history, pred_normal, pred_cos_theta


class SphericalCircleVisualizer:
    """visualizer"""

    @staticmethod
    def plot_sphere_and_circle(points, normal, cos_theta, radius=1.0,
                               title="circle fit on sphere"):
        """

        parameter:
        - points: input points
        - normal: normal vector
        - cos_theta: cos(θ)
        - radius: sphere radius
        """
        fig = plt.figure(figsize=(15, 10))

        # 1. 3D plot
        ax1 = fig.add_subplot(111, projection='3d')

        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 25)
        x = radius * np.outer(np.cos(u), np.sin(v))
        y = radius * np.outer(np.sin(u), np.sin(v))
        z = radius * np.outer(np.ones(np.size(u)), np.cos(v))

        ax1.plot_wireframe(x, y, z, color='lightblue', alpha=0.3,
                           rstride=2, cstride=2)

        # plot input points
        ax1.scatter(points[:, 0], points[:, 1], points[:, 2],
                    c='red', s=20, alpha=0.7, label='input')

        # plot normal vector
        normal = normal / np.linalg.norm(normal)
        ax1.quiver(0, 0, 0, normal[0], normal[1], normal[2],
                   color='green', length=radius * 1.2,
                   arrow_length_ratio=0.1, label='normal v')

        # plot fitted curve
        theta = np.arccos(np.clip(cos_theta, -1, 1))
        circle_points = SphericalCircleVisualizer.generate_circle_points(
            normal, theta, radius, 100
        )
        ax1.plot(circle_points[:, 0], circle_points[:, 1], circle_points[:, 2],
                 'b-', linewidth=2, label='fit circle')

        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title(title)
        ax1.legend()
        ax1.set_box_aspect([1, 1, 1])

        plt.tight_layout()
        return fig

    @staticmethod
    def generate_circle_points(normal, theta, radius=1.0, n_points=100):

        if abs(normal[0]) > 0.1:
            u = np.array([-normal[1], normal[0], 0])
        else:
            u = np.array([0, -normal[2], normal[1]])
        u = u / np.linalg.norm(u)
        v = np.cross(normal, u)

        angles = np.linspace(0, 2 * np.pi, n_points)
        points = []

        for angle in angles:
            point_plane = (np.sin(theta) * np.cos(angle) * u +
                           np.sin(theta) * np.sin(angle) * v)
            point = point_plane + np.cos(theta) * normal
            point = radius * point / np.linalg.norm(point)
            points.append(point)

        return np.array(points)

    @staticmethod
    def plot_training_history(history):
        """plot training history"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))

        # loss curve
        axes[0, 0].plot(history['total_loss'], label='total_loss')
        axes[0, 0].set_title('total_loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()

        axes[0, 1].plot(history['planar_loss'], label='planar_loss', color='orange')
        axes[0, 1].set_title('planar_loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].grid(True, alpha=0.3)

        axes[0, 2].plot(history['spherical_loss'], label='spherical_loss', color='green')
        axes[0, 2].set_title('spherical_loss')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].grid(True, alpha=0.3)

        normals = np.array(history['normal'])
        axes[1, 0].plot(normals[:, 0], label='n_x')
        axes[1, 0].plot(normals[:, 1], label='n_y')
        axes[1, 0].plot(normals[:, 2], label='n_z')
        axes[1, 0].set_title('Normal vector components')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()

        norms = np.linalg.norm(normals, axis=1)
        axes[1, 1].plot(norms, label='|n|', color='purple')
        axes[1, 1].axhline(1.0, color='red', linestyle='--', alpha=0.5)
        axes[1, 1].set_title('normal vector magnitude')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()

        # cos_theta change
        axes[1, 2].plot(history['cos_theta'], label='cosθ', color='brown')
        axes[1, 2].set_title('cosθ parameter')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].legend()

        plt.tight_layout()
        return fig


if __name__ == "__main__":
    model, history, pred_normal, pred_cos_theta = main_example()
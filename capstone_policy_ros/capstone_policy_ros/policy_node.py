import rclpy
from rclpy.node import Node

class PolicyNode(Node):
    def __init__(self):
        super().__init__('policy_node')
        self.get_logger().info('Policy node has been started')
        
        # TODO: Initialize publishers, subscribers, services, actions, timers, etc.
        # Example:
        # self.timer = self.create_timer(1.0, self.timer_callback)

    # def timer_callback(self):
    #     self.get_logger().info('Timer callback executing')

def main(args=None):
    rclpy.init(args=args)
    node = PolicyNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Destroy the node explicitly
        # (optional - otherwise it will be done automatically
        # when the garbage collector destroys the node object)
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()

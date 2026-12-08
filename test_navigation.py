import unittest
import numpy as np
from navigation import *

class NavigationTests(unittest.TestCase):
    def test_perception(self):
        g=scene('static'); np.testing.assert_array_equal(perceive(sensor_image(g)),g)
    def test_noise(self):
        g=scene('noisy'); np.testing.assert_array_equal(perceive(sensor_image(g,True,12)),g)
    def test_invalid_frame(self):
        for x in (None,np.zeros((4,4),np.uint8),np.zeros((288,384),float)):
            with self.assertRaises(ValueError): perceive(x)
    def test_ambiguous(self):
        self.assertTrue(perceive(np.full((288,384),150,np.uint8)).all())
    def test_inflation(self):
        g=np.zeros((7,7),bool); g[3,3]=True; b=inflate(g); self.assertTrue(b[2:5,2:5].all()); self.assertFalse(b[1,1])
    def test_shortest_path(self):
        g=np.zeros((5,5),bool); path=astar(g,(0,0),(4,4)); self.assertEqual(len(path),9)
        self.assertTrue(all(safe_step(g,a,b) for a,b in zip(path,path[1:])))
    def test_blocked(self): self.assertEqual(astar(inflate(scene('blocked')),START,GOAL),[])
    def test_blocked_goal(self): self.assertEqual(astar(inflate(scene('blocked_goal')),START,GOAL),[])
    def test_invalid_coordinates(self):
        with self.assertRaises(ValueError): astar(scene('static'),(-1,0),GOAL)
    def test_guard(self):
        g=np.zeros((5,5),bool); g[2,2]=True
        self.assertFalse(safe_step(g,(2,1),(2,2))); self.assertFalse(safe_step(g,(1,1),(2,2))); self.assertFalse(safe_step(g,(1,1),(1,3)))
    def test_dynamic_replanning(self):
        r,_,_=simulate('dynamic'); self.assertTrue(r['dynamic_inserted']); self.assertGreater(r['route_changes'],0); self.assertEqual(r['status'],'goal_reached')
    def test_dropout(self): self.assertEqual(simulate('dropout')[0]['status'],'sensor_stop')
    def test_all_routes(self):
        for name in ('static','corridor','noisy','dynamic'):
            r,_,snaps=simulate(name); self.assertEqual(r['status'],'goal_reached'); self.assertEqual(r['guard_stops'],0)
            for truth,obs,pos,plan,route,action in snaps:
                if action=='move': self.assertTrue(safe_step(inflate(truth),pos,plan[1]))
    def test_step_limit(self): self.assertEqual(simulate('static',1)[0]['status'],'step_limit')
if __name__=='__main__': unittest.main()
